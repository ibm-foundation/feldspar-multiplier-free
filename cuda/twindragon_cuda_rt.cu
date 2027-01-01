// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Zero-Dependency NVIDIA CUDA Full-Model Transformer Inference Runtime
//
// Zero-copy compatible with Rust `HTwistGroupedDotMatrix` (K=2/3/4/5, G128 & G32)
// and `.fspr` v1/v2/v3/v4 checkpoints (Dense + MoE: Qwen3-MoE, OLMoE, Llama-3, Qwen2).
//
// Features:
//   - Single-instruction `__dp4a` H-Twist decode matvec (K=2/3/4/5, A7 & A8)
//     using exact algebraic adjoint `dot(T(u), x0)` + hoisted odd-level bias!
//   - Hardware FP16 Tensor Core (`nvcuda::wmma` 16x16x16) batched prefill GEMM
//     for both Dense (`64x64x32`) and Expert-Bucketed MoE (`64x32x32`).
//   - Vectorized zero-SRAM Fused RMSNorm + RHT-64 + Quantization.
//   - Parallel multi-SM decode MoE router + zero-barrier 1-warp Top-K.
//   - 8:1 / 4:1 GQA Head-Grouped Split-K Flash-Decoding + Fused RHT-64 + Quant.
//   - Lazy on-demand FP16 KV cache growth (starts at min(max_seq, 2048)).
//   - 2-Stage Parallel On-GPU Greedy Argmax (zero vocab D2H copy).
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

static std::mutex g_cuda_capture_mtx;

using namespace nvcuda;

static constexpr uint32_t TWINDRAGON_ARGMAX_PARTS = 64u;
static constexpr uint32_t TWINDRAGON_GQA_MAX_SPLITS = 32u;

#define TWINDRAGON_CUDA_CHECK(call)                                                        \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[twindragon-cuda] %s:%d CUDA error: %s\n",               \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        }                                                                                \
    } while (0)

// =============================================================================
// Device Warp & Math Helpers
// =============================================================================

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float4 warp_shfl_xor_f4(float4 v, int mask) {
    float4 r;
    r.x = __shfl_xor_sync(0xFFFFFFFFu, v.x, mask);
    r.y = __shfl_xor_sync(0xFFFFFFFFu, v.y, mask);
    r.z = __shfl_xor_sync(0xFFFFFFFFu, v.z, mask);
    r.w = __shfl_xor_sync(0xFFFFFFFFu, v.w, mask);
    return r;
}

__device__ __forceinline__ float warp_prefix_exclusive_sum(float v, uint32_t lane) {
    float x = v;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        float n = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += n;
    }
    float prev = __shfl_up_sync(0xFFFFFFFFu, x, 1);
    return (lane == 0u) ? 0.0f : prev;
}

__device__ __forceinline__ float4 kv_rht_signs(uint32_t lane) {
    uint32_t m = (lane * 2654435761u) ^ 0x9E3779B9u;
    return make_float4(
        (m & 1u) ? -1.0f : 1.0f,
        (m & 2u) ? -1.0f : 1.0f,
        (m & 4u) ? -1.0f : 1.0f,
        (m & 8u) ? -1.0f : 1.0f
    );
}

__device__ __forceinline__ float4 fwht64_in_warp(float4 v, uint32_t lane) {
    v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    float4 p4 = warp_shfl_xor_f4(v, 1);
    v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                            : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
    float4 p8 = warp_shfl_xor_f4(v, 2);
    v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                            : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
    float4 p16 = warp_shfl_xor_f4(v, 4);
    v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                            : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
    float4 p32 = warp_shfl_xor_f4(v, 8);
    v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                            : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
    return make_float4(v.x * 0.125f, v.y * 0.125f, v.z * 0.125f, v.w * 0.125f);
}

__device__ __forceinline__ float4 load_half4_from_u2(uint2 p) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&p.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&p.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void finalize_moe_topk_warp(
    uint32_t lane,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    float top_p,
    uint32_t min_k,
    uint32_t my_id,
    float my_w,
    uint32_t* __restrict__ topk_ids_out,
    float* __restrict__ topk_weights_out
) {
    float w = (lane < top_k) ? my_w : 0.0f;
    float w_sum = warp_sum(w);
    bool keep = (lane < top_k);
    if (top_p < 0.9999f) {
        float cum_before = warp_prefix_exclusive_sum(w, lane);
        uint32_t mk = (min_k > 1u) ? min_k : 1u;
        if (mk > top_k) mk = top_k;
        if (lane >= mk && cum_before >= top_p * w_sum) {
            keep = false;
        }
        w = keep ? w : 0.0f;
        w_sum = warp_sum(w);
    }
    if (lane < top_k) {
        if (keep && norm_topk_prob != 0u && w_sum > 1e-12f) w /= w_sum;
        topk_ids_out[lane] = keep ? my_id : 0xFFFFFFFFu;
        topk_weights_out[lane] = keep ? w : 0.0f;
    }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 load_half4_as_f4(const __half* ptr) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(ptr);
    const __half2 h1 = *reinterpret_cast<const __half2*>(ptr + 2);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
#else
    (void)smem_ptr; (void)gmem_ptr; (void)pred;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// =============================================================================
// Group-Scale Helpers for {G32 (gpb=8), G64 (gpb=4), G128 (gpb=2)} & Zero-Pad
// =============================================================================

__host__ __device__ __forceinline__ uint32_t td_group_elems_from_gpb(uint32_t gpb) {
    return (gpb == 8u) ? 32u : ((gpb == 4u) ? 64u : 128u);
}

__host__ __device__ __forceinline__ uint32_t td_group_idx_from_sub32(uint32_t b, uint32_t g, uint32_t gpb) {
    return (gpb == 8u) ? (b * 8u + g)
         : ((gpb == 4u) ? (b * 4u + (g >> 1)) : (b * 2u + (g >> 2)));
}

__host__ __device__ __forceinline__ uint32_t td_x4_stride(uint32_t ng, uint32_t gpb) {
    return (gpb == 8u) ? (ng * 8u) : ((gpb == 4u) ? (ng * 16u) : (ng * 32u));
}

__device__ __forceinline__ float td_warp128_group_scale(
    float local_max,
    uint32_t lane,
    uint32_t tile,
    uint32_t group_elems,
    float qmax,
    float* sc_base,
    uint32_t num_groups
) {
    if (group_elems == 32u) {
        float m = local_max;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        float sc = m / qmax;
        uint32_t gid = tile * 4u + (lane >> 3);
        if ((lane & 7u) == 0u && gid < num_groups) sc_base[gid] = sc;
        return sc;
    } else if (group_elems == 64u) {
        float m = local_max;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
        float sc = m / qmax;
        uint32_t gid = tile * 2u + (lane >> 4);
        if ((lane & 15u) == 0u && gid < num_groups) sc_base[gid] = sc;
        return sc;
    } else {
        float amax = warp_max(local_max);
        float sc = amax / qmax;
        if (lane == 0u && tile < num_groups) sc_base[tile] = sc;
        return sc;
    }
}

// =============================================================================
// Parameter Structs (passed by value to CUDA kernels)
// =============================================================================

struct RmsNormParams { uint32_t dim; float eps; };
struct RhtQuantParams { uint32_t cols; uint32_t group_elems; uint32_t num_groups; uint32_t has_rht; float qmax; };
struct FusedRmsRhtQuantParams {
    uint32_t dim;
    float eps;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t write_norm;
};
struct HTwistMatvecParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t add_residual;
    uint32_t batch;
};
struct HTwistQkvParams {
    uint32_t q_rows;
    uint32_t k_rows;
    uint32_t v_rows;
    uint32_t q_tgs;
    uint32_t k_tgs;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
};
struct GqaFusedQkRopeParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    float inv_sqrt_hd;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
};
struct QkRopeKvParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
};
struct GqaAttnParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    float inv_sqrt_hd;
};
struct GqaFlashPrefillParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t start_pos;
    uint32_t batch;
    float inv_sqrt_hd;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
};
struct GqaFusedQuantParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    float inv_sqrt_hd;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
};
struct GqaSplitKParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    float inv_sqrt_hd;
    uint32_t n_splits;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t kv_mode; // 0 = F16, 1 = RHT-I8, 2 = RHT-Q4
};
struct QkRopeKvQuantParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
    uint32_t kv_mode; // 1 = RHT-I8, 2 = RHT-Q4
};
struct GqaQuantParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    float inv_sqrt_hd;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t kv_mode; // 1 = RHT-I8, 2 = RHT-Q4
};
struct EmbedHTwistParams {
    uint32_t cols;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t k_bits;
};
struct MoeRouterParams {
    uint32_t dim;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    float top_p;
    uint32_t min_k;
};
struct HTwistMoeGateUpParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t data_stride;
    uint32_t scale_stride;
    uint32_t top_k;
    uint32_t fuse_silu;
};
struct MoeSwiGluQuantParams {
    uint32_t cols;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
};
struct HTwistMoeDownParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t data_stride;
    uint32_t scale_stride;
    uint32_t top_k;
};
struct SigmoidGateAddParams { uint32_t dim; };
struct MoeBucketParams { uint32_t pairs; uint32_t num_experts; uint32_t tile_n_step; uint32_t expert_budget; };
struct HTwistMoeMatmatParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t data_stride;
    uint32_t scale_stride;
    uint32_t top_k;
    uint32_t x_is_pair;
};
struct FusedRmsRhtMoeRouterParams {
    uint32_t dim;
    float eps;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t write_norm;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    float top_p;
    uint32_t min_k;
};
struct MoeScatterReduceParams { uint32_t dim; uint32_t top_k; };

// Placed in __device__ const global memory and read via __ldg() (L1 read-only data cache)
// instead of __constant__ to avoid 32-way warp serialization under divergent per-thread LUT indices!
__device__ const uint32_t F24_LUT_I8X4[64] = {
    0x01010101u, 0xFF010101u, 0x01FF0101u, 0xFFFF0101u, 0x0101FF01u, 0xFF01FF01u, 0x01FFFF01u, 0xFFFFFF01u,
    0x00000002u, 0x00000200u, 0x00020000u, 0x02000000u, 0xFE00FE00u, 0x00FEFE00u, 0x0002FE00u, 0x0200FE00u,
    0xFE0000FEu, 0x00FE00FEu, 0x000200FEu, 0x020000FEu, 0x0000FEFEu, 0x0000FE02u, 0xFEFE0000u, 0xFE020000u,
    0xFF00FF00u, 0x00FFFF00u, 0x0001FF00u, 0x0100FF00u, 0xFF0000FFu, 0x00FF00FFu, 0x000100FFu, 0x010000FFu,
    0xFFFFFFFFu, 0x01FFFFFFu, 0xFF01FFFFu, 0x0101FFFFu, 0xFFFF01FFu, 0x01FF01FFu, 0xFF0101FFu, 0x010101FFu,
    0x000000FEu, 0x0000FE00u, 0x00FE0000u, 0xFE000000u, 0x02000200u, 0x00020200u, 0x00FE0200u, 0xFE000200u,
    0x02000002u, 0x00020002u, 0x00FE0002u, 0xFE000002u, 0x00000202u, 0x000002FEu, 0x02020000u, 0x02FE0000u,
    0x01000100u, 0x00010100u, 0x00FF0100u, 0xFF000100u, 0x01000001u, 0x00010001u, 0x00FF0001u, 0xFF000001u,
};

__device__ const uint32_t F600_LUT_I8X4[256] = {
    0x00000014u, 0x000000ECu, 0x00001400u, 0x0000EC00u, 0x00140000u, 0x00EC0000u, 0x14000000u, 0xEC000000u,
    0x0A0A0A0Au, 0xF60A0A0Au, 0x0AF60A0Au, 0xF6F60A0Au, 0x0A0AF60Au, 0xF60AF60Au, 0x0AF6F60Au, 0xF6F6F60Au,
    0x0A0A0AF6u, 0xF60A0AF6u, 0x0AF60AF6u, 0xF6F60AF6u, 0x0A0AF6F6u, 0xF60AF6F6u, 0x0AF6F6F6u, 0xF6F6F6F6u,
    0x00060A10u, 0x00FA0A10u, 0x0006F610u, 0x00FAF610u, 0x00060AF0u, 0x00FA0AF0u, 0x0006F6F0u, 0x00FAF6F0u,
    0x0A000610u, 0xF6000610u, 0x0A00FA10u, 0xF600FA10u, 0x0A0006F0u, 0xF60006F0u, 0x0A00FAF0u, 0xF600FAF0u,
    0x060A0010u, 0xFA0A0010u, 0x06F60010u, 0xFAF60010u, 0x060A00F0u, 0xFA0A00F0u, 0x06F600F0u, 0xFAF600F0u,
    0x0600100Au, 0xFA00100Au, 0x0600F00Au, 0xFA00F00Au, 0x060010F6u, 0xFA0010F6u, 0x0600F0F6u, 0xFA00F0F6u,
    0x0010060Au, 0x00F0060Au, 0x0010FA0Au, 0x00F0FA0Au, 0x001006F6u, 0x00F006F6u, 0x0010FAF6u, 0x00F0FAF6u,
    0x1006000Au, 0xF006000Au, 0x10FA000Au, 0xF0FA000Au, 0x100600F6u, 0xF00600F6u, 0x10FA00F6u, 0xF0FA00F6u,
    0x000A1006u, 0x00F61006u, 0x000AF006u, 0x00F6F006u, 0x000A10FAu, 0x00F610FAu, 0x000AF0FAu, 0x00F6F0FAu,
    0x10000A06u, 0xF0000A06u, 0x1000F606u, 0xF000F606u, 0x10000AFAu, 0xF0000AFAu, 0x1000F6FAu, 0xF000F6FAu,
    0x0A100006u, 0xF6100006u, 0x0AF00006u, 0xF6F00006u, 0x0A1000FAu, 0xF61000FAu, 0x0AF000FAu, 0xF6F000FAu,
    0x0A061000u, 0xF6061000u, 0x0AFA1000u, 0xF6FA1000u, 0x0A06F000u, 0xF606F000u, 0x0AFAF000u, 0xF6FAF000u,
    0x06100A00u, 0xFA100A00u, 0x06F00A00u, 0xFAF00A00u, 0x0610F600u, 0xFA10F600u, 0x06F0F600u, 0xFAF0F600u,
    0x100A0600u, 0xF00A0600u, 0x10F60600u, 0xF0F60600u, 0x100AFA00u, 0xF00AFA00u, 0x10F6FA00u, 0xF0F6FA00u,
    0x0000001Eu, 0x000000E2u, 0x00001E00u, 0x0000E200u, 0x001E0000u, 0x00E20000u, 0x1E000000u, 0xE2000000u,
    0x0F0F0F0Fu, 0xF10F0F0Fu, 0x0FF10F0Fu, 0xF1F10F0Fu, 0x0F0FF10Fu, 0xF10FF10Fu, 0x0FF1F10Fu, 0xF1F1F10Fu,
    0x0F0F0FF1u, 0xF10F0FF1u, 0x0FF10FF1u, 0xF1F10FF1u, 0x0F0FF1F1u, 0xF10FF1F1u, 0x0FF1F1F1u, 0xF1F1F1F1u,
    0x00090F18u, 0x00F70F18u, 0x0009F118u, 0x00F7F118u, 0x00090FE8u, 0x00F70FE8u, 0x0009F1E8u, 0x00F7F1E8u,
    0x0F000918u, 0xF1000918u, 0x0F00F718u, 0xF100F718u, 0x0F0009E8u, 0xF10009E8u, 0x0F00F7E8u, 0xF100F7E8u,
    0x090F0018u, 0xF70F0018u, 0x09F10018u, 0xF7F10018u, 0x090F00E8u, 0xF70F00E8u, 0x09F100E8u, 0xF7F100E8u,
    0x0900180Fu, 0xF700180Fu, 0x0900E80Fu, 0xF700E80Fu, 0x090018F1u, 0xF70018F1u, 0x0900E8F1u, 0xF700E8F1u,
    0x0018090Fu, 0x00E8090Fu, 0x0018F70Fu, 0x00E8F70Fu, 0x001809F1u, 0x00E809F1u, 0x0018F7F1u, 0x00E8F7F1u,
    0x1809000Fu, 0xE809000Fu, 0x18F7000Fu, 0xE8F7000Fu, 0x180900F1u, 0xE80900F1u, 0x18F700F1u, 0xE8F700F1u,
    0x000F1809u, 0x00F11809u, 0x000FE809u, 0x00F1E809u, 0x000F18F7u, 0x00F118F7u, 0x000FE8F7u, 0x00F1E8F7u,
    0x18000F09u, 0xE8000F09u, 0x1800F109u, 0xE800F109u, 0x18000FF7u, 0xE8000FF7u, 0x1800F1F7u, 0xE800F1F7u,
    0x0F180009u, 0xF1180009u, 0x0FE80009u, 0xF1E80009u, 0x0F1800F7u, 0xF11800F7u, 0x0FE800F7u, 0xF1E800F7u,
    0x0F091800u, 0xF1091800u, 0x0FF71800u, 0xF1F71800u, 0x0F09E800u, 0xF109E800u, 0x0FF7E800u, 0xF1F7E800u,
    0x09180F00u, 0xF7180F00u, 0x09E80F00u, 0xF7E80F00u, 0x0918F100u, 0xF718F100u, 0x09E8F100u, 0xF7E8F100u,
    0x180F0900u, 0xE80F0900u, 0x18F10900u, 0xE8F10900u, 0x180FF700u, 0xE80FF700u, 0x18F1F700u, 0xE8F1F700u,
    0x05050505u, 0xFB050505u, 0x05FB0505u, 0xFBFB0505u, 0x0505FB05u, 0xFB05FB05u, 0x05FBFB05u, 0xFBFBFB05u,
    0x050505FBu, 0xFB0505FBu, 0x05FB05FBu, 0xFBFB05FBu, 0x0505FBFBu, 0xFB05FBFBu, 0x05FBFBFBu, 0xFBFBFBFBu,
};

// E-Twist LUTs in __device__ __align__(16) const global memory (vectorized LDG.128 -> STS.128,
// zero __constant__ 32-way LDC serialization):
//   - ETWIST_FULL_T2_I8X4[2048] (8 KB):      Decode E2-Twist flat LUT, index = (h << 4) | t
//   - ETWIST_BASE_T2_I8X4[784]  (3.06 KB):   Prefill E2-Twist octave-factored LUT (49 x 16)
//   - ETWIST_BASE_T3_I8X4[3136] (12.25 KB):  Decode E3-Twist octave-factored LUT (49 x 64)
//   - ETWIST_HT_T3_I8X4[512]    (2 KB):      Prefill E3-Twist compact [head(128) | tail(384)]
__device__ __align__(16) const uint32_t ETWIST_FULL_T2_I8X4[2048] = {
    0x00000400u, 0x00000402u, 0x01010501u, 0xFF010501u, 0x000002FEu, 0x00000200u, 0x010103FFu, 0xFF0103FFu, 0xFE000200u, 0xFE000202u, 0xFF010301u, 0xFD010301u, 0x00FE0200u, 0x00FE0202u, 0x01FF0301u, 0xFFFF0301u,
    0x000000FCu, 0x000000FEu, 0x010101FDu, 0xFF0101FDu, 0x0000FEFAu, 0x0000FEFCu, 0x0101FFFBu, 0xFF01FFFBu, 0xFE00FEFCu, 0xFE00FEFEu, 0xFF01FFFDu, 0xFD01FFFDu, 0x00FEFEFCu, 0x00FEFEFEu, 0x01FFFFFDu, 0xFFFFFFFDu,
    0x04000000u, 0x04000002u, 0x05010101u, 0x03010101u, 0x0400FEFEu, 0x0400FE00u, 0x0501FFFFu, 0x0301FFFFu, 0x0200FE00u, 0x0200FE02u, 0x0301FF01u, 0x0101FF01u, 0x04FEFE00u, 0x04FEFE02u, 0x05FFFF01u, 0x03FFFF01u,
    0x00FC0000u, 0x00FC0002u, 0x01FD0101u, 0xFFFD0101u, 0x00FCFEFEu, 0x00FCFE00u, 0x01FDFFFFu, 0xFFFDFFFFu, 0xFEFCFE00u, 0xFEFCFE02u, 0xFFFDFF01u, 0xFDFDFF01u, 0x00FAFE00u, 0x00FAFE02u, 0x01FBFF01u, 0xFFFBFF01u,
    0x02FE02FEu, 0x02FE0200u, 0x03FF03FFu, 0x01FF03FFu, 0x02FE00FCu, 0x02FE00FEu, 0x03FF01FDu, 0x01FF01FDu, 0x00FE00FEu, 0x00FE0000u, 0x01FF01FFu, 0xFFFF01FFu, 0x02FC00FEu, 0x02FC0000u, 0x03FD01FFu, 0x01FD01FFu,
    0x020202FEu, 0x02020200u, 0x030303FFu, 0x010303FFu, 0x020200FCu, 0x020200FEu, 0x030301FDu, 0x010301FDu, 0x000200FEu, 0x00020000u, 0x010301FFu, 0xFF0301FFu, 0x020000FEu, 0x02000000u, 0x030101FFu, 0x010101FFu,
    0xFEFE02FEu, 0xFEFE0200u, 0xFFFF03FFu, 0xFDFF03FFu, 0xFEFE00FCu, 0xFEFE00FEu, 0xFFFF01FDu, 0xFDFF01FDu, 0xFCFE00FEu, 0xFCFE0000u, 0xFDFF01FFu, 0xFBFF01FFu, 0xFEFC00FEu, 0xFEFC0000u, 0xFFFD01FFu, 0xFDFD01FFu,
    0xFE0202FEu, 0xFE020200u, 0xFF0303FFu, 0xFD0303FFu, 0xFE0200FCu, 0xFE0200FEu, 0xFF0301FDu, 0xFD0301FDu, 0xFC0200FEu, 0xFC020000u, 0xFD0301FFu, 0xFB0301FFu, 0xFE0000FEu, 0xFE000000u, 0xFF0101FFu, 0xFD0101FFu,
    0x02FE0202u, 0x02FE0204u, 0x03FF0303u, 0x01FF0303u, 0x02FE0000u, 0x02FE0002u, 0x03FF0101u, 0x01FF0101u, 0x00FE0002u, 0x00FE0004u, 0x01FF0103u, 0xFFFF0103u, 0x02FC0002u, 0x02FC0004u, 0x03FD0103u, 0x01FD0103u,
    0x02020202u, 0x02020204u, 0x03030303u, 0x01030303u, 0x02020000u, 0x02020002u, 0x03030101u, 0x01030101u, 0x00020002u, 0x00020004u, 0x01030103u, 0xFF030103u, 0x02000002u, 0x02000004u, 0x03010103u, 0x01010103u,
    0xFEFE0202u, 0xFEFE0204u, 0xFFFF0303u, 0xFDFF0303u, 0xFEFE0000u, 0xFEFE0002u, 0xFFFF0101u, 0xFDFF0101u, 0xFCFE0002u, 0xFCFE0004u, 0xFDFF0103u, 0xFBFF0103u, 0xFEFC0002u, 0xFEFC0004u, 0xFFFD0103u, 0xFDFD0103u,
    0xFE020202u, 0xFE020204u, 0xFF030303u, 0xFD030303u, 0xFE020000u, 0xFE020002u, 0xFF030101u, 0xFD030101u, 0xFC020002u, 0xFC020004u, 0xFD030103u, 0xFB030103u, 0xFE000002u, 0xFE000004u, 0xFF010103u, 0xFD010103u,
    0x0000FC00u, 0x0000FC02u, 0x0101FD01u, 0xFF01FD01u, 0x0000FAFEu, 0x0000FA00u, 0x0101FBFFu, 0xFF01FBFFu, 0xFE00FA00u, 0xFE00FA02u, 0xFF01FB01u, 0xFD01FB01u, 0x00FEFA00u, 0x00FEFA02u, 0x01FFFB01u, 0xFFFFFB01u,
    0x00000004u, 0x00000006u, 0x01010105u, 0xFF010105u, 0x0000FE02u, 0x0000FE04u, 0x0101FF03u, 0xFF01FF03u, 0xFE00FE04u, 0xFE00FE06u, 0xFF01FF05u, 0xFD01FF05u, 0x00FEFE04u, 0x00FEFE06u, 0x01FFFF05u, 0xFFFFFF05u,
    0xFC000000u, 0xFC000002u, 0xFD010101u, 0xFB010101u, 0xFC00FEFEu, 0xFC00FE00u, 0xFD01FFFFu, 0xFB01FFFFu, 0xFA00FE00u, 0xFA00FE02u, 0xFB01FF01u, 0xF901FF01u, 0xFCFEFE00u, 0xFCFEFE02u, 0xFDFFFF01u, 0xFBFFFF01u,
    0x00040000u, 0x00040002u, 0x01050101u, 0xFF050101u, 0x0004FEFEu, 0x0004FE00u, 0x0105FFFFu, 0xFF05FFFFu, 0xFE04FE00u, 0xFE04FE02u, 0xFF05FF01u, 0xFD05FF01u, 0x0002FE00u, 0x0002FE02u, 0x0103FF01u, 0xFF03FF01u,
    0xFE02FE02u, 0xFE02FE04u, 0xFF03FF03u, 0xFD03FF03u, 0xFE02FC00u, 0xFE02FC02u, 0xFF03FD01u, 0xFD03FD01u, 0xFC02FC02u, 0xFC02FC04u, 0xFD03FD03u, 0xFB03FD03u, 0xFE00FC02u, 0xFE00FC04u, 0xFF01FD03u, 0xFD01FD03u,
    0xFEFEFE02u, 0xFEFEFE04u, 0xFFFFFF03u, 0xFDFFFF03u, 0xFEFEFC00u, 0xFEFEFC02u, 0xFFFFFD01u, 0xFDFFFD01u, 0xFCFEFC02u, 0xFCFEFC04u, 0xFDFFFD03u, 0xFBFFFD03u, 0xFEFCFC02u, 0xFEFCFC04u, 0xFFFDFD03u, 0xFDFDFD03u,
    0x0202FE02u, 0x0202FE04u, 0x0303FF03u, 0x0103FF03u, 0x0202FC00u, 0x0202FC02u, 0x0303FD01u, 0x0103FD01u, 0x0002FC02u, 0x0002FC04u, 0x0103FD03u, 0xFF03FD03u, 0x0200FC02u, 0x0200FC04u, 0x0301FD03u, 0x0101FD03u,
    0x02FEFE02u, 0x02FEFE04u, 0x03FFFF03u, 0x01FFFF03u, 0x02FEFC00u, 0x02FEFC02u, 0x03FFFD01u, 0x01FFFD01u, 0x00FEFC02u, 0x00FEFC04u, 0x01FFFD03u, 0xFFFFFD03u, 0x02FCFC02u, 0x02FCFC04u, 0x03FDFD03u, 0x01FDFD03u,
    0xFE02FEFEu, 0xFE02FE00u, 0xFF03FFFFu, 0xFD03FFFFu, 0xFE02FCFCu, 0xFE02FCFEu, 0xFF03FDFDu, 0xFD03FDFDu, 0xFC02FCFEu, 0xFC02FC00u, 0xFD03FDFFu, 0xFB03FDFFu, 0xFE00FCFEu, 0xFE00FC00u, 0xFF01FDFFu, 0xFD01FDFFu,
    0xFEFEFEFEu, 0xFEFEFE00u, 0xFFFFFFFFu, 0xFDFFFFFFu, 0xFEFEFCFCu, 0xFEFEFCFEu, 0xFFFFFDFDu, 0xFDFFFDFDu, 0xFCFEFCFEu, 0xFCFEFC00u, 0xFDFFFDFFu, 0xFBFFFDFFu, 0xFEFCFCFEu, 0xFEFCFC00u, 0xFFFDFDFFu, 0xFDFDFDFFu,
    0x0202FEFEu, 0x0202FE00u, 0x0303FFFFu, 0x0103FFFFu, 0x0202FCFCu, 0x0202FCFEu, 0x0303FDFDu, 0x0103FDFDu, 0x0002FCFEu, 0x0002FC00u, 0x0103FDFFu, 0xFF03FDFFu, 0x0200FCFEu, 0x0200FC00u, 0x0301FDFFu, 0x0101FDFFu,
    0x02FEFEFEu, 0x02FEFE00u, 0x03FFFFFFu, 0x01FFFFFFu, 0x02FEFCFCu, 0x02FEFCFEu, 0x03FFFDFDu, 0x01FFFDFDu, 0x00FEFCFEu, 0x00FEFC00u, 0x01FFFDFFu, 0xFFFFFDFFu, 0x02FCFCFEu, 0x02FCFC00u, 0x03FDFDFFu, 0x01FDFDFFu,
    0x0000FC04u, 0x0000FA02u, 0xFE00FA04u, 0x00FEFA04u, 0x00000004u, 0x0000FE02u, 0xFE00FE04u, 0x00FEFE04u, 0x02FEFE02u, 0x02FEFC00u, 0x00FEFC02u, 0x02FCFC02u, 0x0202FE02u, 0x0202FC00u, 0x0002FC02u, 0x0200FC02u,
    0x00000404u, 0x00000202u, 0xFE000204u, 0x00FE0204u, 0x00000804u, 0x00000602u, 0xFE000604u, 0x00FE0604u, 0x02FE0602u, 0x02FE0400u, 0x00FE0402u, 0x02FC0402u, 0x02020602u, 0x02020400u, 0x00020402u, 0x02000402u,
    0xFC040000u, 0xFC04FEFEu, 0xFA04FE00u, 0xFC02FE00u, 0xFC040400u, 0xFC0402FEu, 0xFA040200u, 0xFC020200u, 0xFE0202FEu, 0xFE0200FCu, 0xFC0200FEu, 0xFE0000FEu, 0xFE0602FEu, 0xFE0600FCu, 0xFC0600FEu, 0xFE0400FEu,
    0x04040000u, 0x0404FEFEu, 0x0204FE00u, 0x0402FE00u, 0x04040400u, 0x040402FEu, 0x02040200u, 0x04020200u, 0x060202FEu, 0x060200FCu, 0x040200FEu, 0x060000FEu, 0x060602FEu, 0x060600FCu, 0x040600FEu, 0x060400FEu,
    0x00040004u, 0x0004FE02u, 0xFE04FE04u, 0x0002FE04u, 0x00040404u, 0x00040202u, 0xFE040204u, 0x00020204u, 0x02020202u, 0x02020000u, 0x00020002u, 0x02000002u, 0x02060202u, 0x02060000u, 0x00060002u, 0x02040002u,
    0xFC000004u, 0xFC00FE02u, 0xFA00FE04u, 0xFCFEFE04u, 0xFC000404u, 0xFC000202u, 0xFA000204u, 0xFCFE0204u, 0xFEFE0202u, 0xFEFE0000u, 0xFCFE0002u, 0xFEFC0002u, 0xFE020202u, 0xFE020000u, 0xFC020002u, 0xFE000002u,
    0x04000004u, 0x0400FE02u, 0x0200FE04u, 0x04FEFE04u, 0x04000404u, 0x04000202u, 0x02000204u, 0x04FE0204u, 0x06FE0202u, 0x06FE0000u, 0x04FE0002u, 0x06FC0002u, 0x06020202u, 0x06020000u, 0x04020002u, 0x06000002u,
    0x00FC0004u, 0x00FCFE02u, 0xFEFCFE04u, 0x00FAFE04u, 0x00FC0404u, 0x00FC0202u, 0xFEFC0204u, 0x00FA0204u, 0x02FA0202u, 0x02FA0000u, 0x00FA0002u, 0x02F80002u, 0x02FE0202u, 0x02FE0000u, 0x00FE0002u, 0x02FC0002u,
    0x0004FC00u, 0x0004FAFEu, 0xFE04FA00u, 0x0002FA00u, 0x00040000u, 0x0004FEFEu, 0xFE04FE00u, 0x0002FE00u, 0x0202FEFEu, 0x0202FCFCu, 0x0002FCFEu, 0x0200FCFEu, 0x0206FEFEu, 0x0206FCFCu, 0x0006FCFEu, 0x0204FCFEu,
    0xFC00FC00u, 0xFC00FAFEu, 0xFA00FA00u, 0xFCFEFA00u, 0xFC000000u, 0xFC00FEFEu, 0xFA00FE00u, 0xFCFEFE00u, 0xFEFEFEFEu, 0xFEFEFCFCu, 0xFCFEFCFEu, 0xFEFCFCFEu, 0xFE02FEFEu, 0xFE02FCFCu, 0xFC02FCFEu, 0xFE00FCFEu,
    0x0400FC00u, 0x0400FAFEu, 0x0200FA00u, 0x04FEFA00u, 0x04000000u, 0x0400FEFEu, 0x0200FE00u, 0x04FEFE00u, 0x06FEFEFEu, 0x06FEFCFCu, 0x04FEFCFEu, 0x06FCFCFEu, 0x0602FEFEu, 0x0602FCFCu, 0x0402FCFEu, 0x0600FCFEu,
    0x00FCFC00u, 0x00FCFAFEu, 0xFEFCFA00u, 0x00FAFA00u, 0x00FC0000u, 0x00FCFEFEu, 0xFEFCFE00u, 0x00FAFE00u, 0x02FAFEFEu, 0x02FAFCFCu, 0x00FAFCFEu, 0x02F8FCFEu, 0x02FEFEFEu, 0x02FEFCFCu, 0x00FEFCFEu, 0x02FCFCFEu,
    0x000004FCu, 0x000002FAu, 0xFE0002FCu, 0x00FE02FCu, 0x000008FCu, 0x000006FAu, 0xFE0006FCu, 0x00FE06FCu, 0x02FE06FAu, 0x02FE04F8u, 0x00FE04FAu, 0x02FC04FAu, 0x020206FAu, 0x020204F8u, 0x000204FAu, 0x020004FAu,
    0x0000FCFCu, 0x0000FAFAu, 0xFE00FAFCu, 0x00FEFAFCu, 0x000000FCu, 0x0000FEFAu, 0xFE00FEFCu, 0x00FEFEFCu, 0x02FEFEFAu, 0x02FEFCF8u, 0x00FEFCFAu, 0x02FCFCFAu, 0x0202FEFAu, 0x0202FCF8u, 0x0002FCFAu, 0x0200FCFAu,
    0x04FC0000u, 0x04FCFEFEu, 0x02FCFE00u, 0x04FAFE00u, 0x04FC0400u, 0x04FC02FEu, 0x02FC0200u, 0x04FA0200u, 0x06FA02FEu, 0x06FA00FCu, 0x04FA00FEu, 0x06F800FEu, 0x06FE02FEu, 0x06FE00FCu, 0x04FE00FEu, 0x06FC00FEu,
    0xFCFC0000u, 0xFCFCFEFEu, 0xFAFCFE00u, 0xFCFAFE00u, 0xFCFC0400u, 0xFCFC02FEu, 0xFAFC0200u, 0xFCFA0200u, 0xFEFA02FEu, 0xFEFA00FCu, 0xFCFA00FEu, 0xFEF800FEu, 0xFEFE02FEu, 0xFEFE00FCu, 0xFCFE00FEu, 0xFEFC00FEu,
    0x00FC00FCu, 0x00FCFEFAu, 0xFEFCFEFCu, 0x00FAFEFCu, 0x00FC04FCu, 0x00FC02FAu, 0xFEFC02FCu, 0x00FA02FCu, 0x02FA02FAu, 0x02FA00F8u, 0x00FA00FAu, 0x02F800FAu, 0x02FE02FAu, 0x02FE00F8u, 0x00FE00FAu, 0x02FC00FAu,
    0x040000FCu, 0x0400FEFAu, 0x0200FEFCu, 0x04FEFEFCu, 0x040004FCu, 0x040002FAu, 0x020002FCu, 0x04FE02FCu, 0x06FE02FAu, 0x06FE00F8u, 0x04FE00FAu, 0x06FC00FAu, 0x060202FAu, 0x060200F8u, 0x040200FAu, 0x060000FAu,
    0xFC0000FCu, 0xFC00FEFAu, 0xFA00FEFCu, 0xFCFEFEFCu, 0xFC0004FCu, 0xFC0002FAu, 0xFA0002FCu, 0xFCFE02FCu, 0xFEFE02FAu, 0xFEFE00F8u, 0xFCFE00FAu, 0xFEFC00FAu, 0xFE0202FAu, 0xFE0200F8u, 0xFC0200FAu, 0xFE0000FAu,
    0x000400FCu, 0x0004FEFAu, 0xFE04FEFCu, 0x0002FEFCu, 0x000404FCu, 0x000402FAu, 0xFE0402FCu, 0x000202FCu, 0x020202FAu, 0x020200F8u, 0x000200FAu, 0x020000FAu, 0x020602FAu, 0x020600F8u, 0x000600FAu, 0x020400FAu,
    0x00FC0400u, 0x00FC02FEu, 0xFEFC0200u, 0x00FA0200u, 0x00FC0800u, 0x00FC06FEu, 0xFEFC0600u, 0x00FA0600u, 0x02FA06FEu, 0x02FA04FCu, 0x00FA04FEu, 0x02F804FEu, 0x02FE06FEu, 0x02FE04FCu, 0x00FE04FEu, 0x02FC04FEu,
    0x04000400u, 0x040002FEu, 0x02000200u, 0x04FE0200u, 0x04000800u, 0x040006FEu, 0x02000600u, 0x04FE0600u, 0x06FE06FEu, 0x06FE04FCu, 0x04FE04FEu, 0x06FC04FEu, 0x060206FEu, 0x060204FCu, 0x040204FEu, 0x060004FEu,
    0xFC000400u, 0xFC0002FEu, 0xFA000200u, 0xFCFE0200u, 0xFC000800u, 0xFC0006FEu, 0xFA000600u, 0xFCFE0600u, 0xFEFE06FEu, 0xFEFE04FCu, 0xFCFE04FEu, 0xFEFC04FEu, 0xFE0206FEu, 0xFE0204FCu, 0xFC0204FEu, 0xFE0004FEu,
    0x00040400u, 0x000402FEu, 0xFE040200u, 0x00020200u, 0x00040800u, 0x000406FEu, 0xFE040600u, 0x00020600u, 0x020206FEu, 0x020204FCu, 0x000204FEu, 0x020004FEu, 0x020606FEu, 0x020604FCu, 0x000604FEu, 0x020404FEu,
    0x00000800u, 0x00000804u, 0x02020A02u, 0xFE020A02u, 0x000004FCu, 0x00000400u, 0x020206FEu, 0xFE0206FEu, 0xFC000400u, 0xFC000404u, 0xFE020602u, 0xFA020602u, 0x00FC0400u, 0x00FC0404u, 0x02FE0602u, 0xFEFE0602u,
    0x000000F8u, 0x000000FCu, 0x020202FAu, 0xFE0202FAu, 0x0000FCF4u, 0x0000FCF8u, 0x0202FEF6u, 0xFE02FEF6u, 0xFC00FCF8u, 0xFC00FCFCu, 0xFE02FEFAu, 0xFA02FEFAu, 0x00FCFCF8u, 0x00FCFCFCu, 0x02FEFEFAu, 0xFEFEFEFAu,
    0x08000000u, 0x08000004u, 0x0A020202u, 0x06020202u, 0x0800FCFCu, 0x0800FC00u, 0x0A02FEFEu, 0x0602FEFEu, 0x0400FC00u, 0x0400FC04u, 0x0602FE02u, 0x0202FE02u, 0x08FCFC00u, 0x08FCFC04u, 0x0AFEFE02u, 0x06FEFE02u,
    0x00F80000u, 0x00F80004u, 0x02FA0202u, 0xFEFA0202u, 0x00F8FCFCu, 0x00F8FC00u, 0x02FAFEFEu, 0xFEFAFEFEu, 0xFCF8FC00u, 0xFCF8FC04u, 0xFEFAFE02u, 0xFAFAFE02u, 0x00F4FC00u, 0x00F4FC04u, 0x02F6FE02u, 0xFEF6FE02u,
    0x04FC04FCu, 0x04FC0400u, 0x06FE06FEu, 0x02FE06FEu, 0x04FC00F8u, 0x04FC00FCu, 0x06FE02FAu, 0x02FE02FAu, 0x00FC00FCu, 0x00FC0000u, 0x02FE02FEu, 0xFEFE02FEu, 0x04F800FCu, 0x04F80000u, 0x06FA02FEu, 0x02FA02FEu,
    0x040404FCu, 0x04040400u, 0x060606FEu, 0x020606FEu, 0x040400F8u, 0x040400FCu, 0x060602FAu, 0x020602FAu, 0x000400FCu, 0x00040000u, 0x020602FEu, 0xFE0602FEu, 0x040000FCu, 0x04000000u, 0x060202FEu, 0x020202FEu,
    0xFCFC04FCu, 0xFCFC0400u, 0xFEFE06FEu, 0xFAFE06FEu, 0xFCFC00F8u, 0xFCFC00FCu, 0xFEFE02FAu, 0xFAFE02FAu, 0xF8FC00FCu, 0xF8FC0000u, 0xFAFE02FEu, 0xF6FE02FEu, 0xFCF800FCu, 0xFCF80000u, 0xFEFA02FEu, 0xFAFA02FEu,
    0xFC0404FCu, 0xFC040400u, 0xFE0606FEu, 0xFA0606FEu, 0xFC0400F8u, 0xFC0400FCu, 0xFE0602FAu, 0xFA0602FAu, 0xF80400FCu, 0xF8040000u, 0xFA0602FEu, 0xF60602FEu, 0xFC0000FCu, 0xFC000000u, 0xFE0202FEu, 0xFA0202FEu,
    0x04FC0404u, 0x04FC0408u, 0x06FE0606u, 0x02FE0606u, 0x04FC0000u, 0x04FC0004u, 0x06FE0202u, 0x02FE0202u, 0x00FC0004u, 0x00FC0008u, 0x02FE0206u, 0xFEFE0206u, 0x04F80004u, 0x04F80008u, 0x06FA0206u, 0x02FA0206u,
    0x04040404u, 0x04040408u, 0x06060606u, 0x02060606u, 0x04040000u, 0x04040004u, 0x06060202u, 0x02060202u, 0x00040004u, 0x00040008u, 0x02060206u, 0xFE060206u, 0x04000004u, 0x04000008u, 0x06020206u, 0x02020206u,
    0xFCFC0404u, 0xFCFC0408u, 0xFEFE0606u, 0xFAFE0606u, 0xFCFC0000u, 0xFCFC0004u, 0xFEFE0202u, 0xFAFE0202u, 0xF8FC0004u, 0xF8FC0008u, 0xFAFE0206u, 0xF6FE0206u, 0xFCF80004u, 0xFCF80008u, 0xFEFA0206u, 0xFAFA0206u,
    0xFC040404u, 0xFC040408u, 0xFE060606u, 0xFA060606u, 0xFC040000u, 0xFC040004u, 0xFE060202u, 0xFA060202u, 0xF8040004u, 0xF8040008u, 0xFA060206u, 0xF6060206u, 0xFC000004u, 0xFC000008u, 0xFE020206u, 0xFA020206u,
    0x0000F800u, 0x0000F804u, 0x0202FA02u, 0xFE02FA02u, 0x0000F4FCu, 0x0000F400u, 0x0202F6FEu, 0xFE02F6FEu, 0xFC00F400u, 0xFC00F404u, 0xFE02F602u, 0xFA02F602u, 0x00FCF400u, 0x00FCF404u, 0x02FEF602u, 0xFEFEF602u,
    0x00000008u, 0x0000000Cu, 0x0202020Au, 0xFE02020Au, 0x0000FC04u, 0x0000FC08u, 0x0202FE06u, 0xFE02FE06u, 0xFC00FC08u, 0xFC00FC0Cu, 0xFE02FE0Au, 0xFA02FE0Au, 0x00FCFC08u, 0x00FCFC0Cu, 0x02FEFE0Au, 0xFEFEFE0Au,
    0xF8000000u, 0xF8000004u, 0xFA020202u, 0xF6020202u, 0xF800FCFCu, 0xF800FC00u, 0xFA02FEFEu, 0xF602FEFEu, 0xF400FC00u, 0xF400FC04u, 0xF602FE02u, 0xF202FE02u, 0xF8FCFC00u, 0xF8FCFC04u, 0xFAFEFE02u, 0xF6FEFE02u,
    0x00080000u, 0x00080004u, 0x020A0202u, 0xFE0A0202u, 0x0008FCFCu, 0x0008FC00u, 0x020AFEFEu, 0xFE0AFEFEu, 0xFC08FC00u, 0xFC08FC04u, 0xFE0AFE02u, 0xFA0AFE02u, 0x0004FC00u, 0x0004FC04u, 0x0206FE02u, 0xFE06FE02u,
    0xFC04FC04u, 0xFC04FC08u, 0xFE06FE06u, 0xFA06FE06u, 0xFC04F800u, 0xFC04F804u, 0xFE06FA02u, 0xFA06FA02u, 0xF804F804u, 0xF804F808u, 0xFA06FA06u, 0xF606FA06u, 0xFC00F804u, 0xFC00F808u, 0xFE02FA06u, 0xFA02FA06u,
    0xFCFCFC04u, 0xFCFCFC08u, 0xFEFEFE06u, 0xFAFEFE06u, 0xFCFCF800u, 0xFCFCF804u, 0xFEFEFA02u, 0xFAFEFA02u, 0xF8FCF804u, 0xF8FCF808u, 0xFAFEFA06u, 0xF6FEFA06u, 0xFCF8F804u, 0xFCF8F808u, 0xFEFAFA06u, 0xFAFAFA06u,
    0x0404FC04u, 0x0404FC08u, 0x0606FE06u, 0x0206FE06u, 0x0404F800u, 0x0404F804u, 0x0606FA02u, 0x0206FA02u, 0x0004F804u, 0x0004F808u, 0x0206FA06u, 0xFE06FA06u, 0x0400F804u, 0x0400F808u, 0x0602FA06u, 0x0202FA06u,
    0x04FCFC04u, 0x04FCFC08u, 0x06FEFE06u, 0x02FEFE06u, 0x04FCF800u, 0x04FCF804u, 0x06FEFA02u, 0x02FEFA02u, 0x00FCF804u, 0x00FCF808u, 0x02FEFA06u, 0xFEFEFA06u, 0x04F8F804u, 0x04F8F808u, 0x06FAFA06u, 0x02FAFA06u,
    0xFC04FCFCu, 0xFC04FC00u, 0xFE06FEFEu, 0xFA06FEFEu, 0xFC04F8F8u, 0xFC04F8FCu, 0xFE06FAFAu, 0xFA06FAFAu, 0xF804F8FCu, 0xF804F800u, 0xFA06FAFEu, 0xF606FAFEu, 0xFC00F8FCu, 0xFC00F800u, 0xFE02FAFEu, 0xFA02FAFEu,
    0xFCFCFCFCu, 0xFCFCFC00u, 0xFEFEFEFEu, 0xFAFEFEFEu, 0xFCFCF8F8u, 0xFCFCF8FCu, 0xFEFEFAFAu, 0xFAFEFAFAu, 0xF8FCF8FCu, 0xF8FCF800u, 0xFAFEFAFEu, 0xF6FEFAFEu, 0xFCF8F8FCu, 0xFCF8F800u, 0xFEFAFAFEu, 0xFAFAFAFEu,
    0x0404FCFCu, 0x0404FC00u, 0x0606FEFEu, 0x0206FEFEu, 0x0404F8F8u, 0x0404F8FCu, 0x0606FAFAu, 0x0206FAFAu, 0x0004F8FCu, 0x0004F800u, 0x0206FAFEu, 0xFE06FAFEu, 0x0400F8FCu, 0x0400F800u, 0x0602FAFEu, 0x0202FAFEu,
    0x04FCFCFCu, 0x04FCFC00u, 0x06FEFEFEu, 0x02FEFEFEu, 0x04FCF8F8u, 0x04FCF8FCu, 0x06FEFAFAu, 0x02FEFAFAu, 0x00FCF8FCu, 0x00FCF800u, 0x02FEFAFEu, 0xFEFEFAFEu, 0x04F8F8FCu, 0x04F8F800u, 0x06FAFAFEu, 0x02FAFAFEu,
    0x0000F808u, 0x0000F404u, 0xFC00F408u, 0x00FCF408u, 0x00000008u, 0x0000FC04u, 0xFC00FC08u, 0x00FCFC08u, 0x04FCFC04u, 0x04FCF800u, 0x00FCF804u, 0x04F8F804u, 0x0404FC04u, 0x0404F800u, 0x0004F804u, 0x0400F804u,
    0x00000808u, 0x00000404u, 0xFC000408u, 0x00FC0408u, 0x00001008u, 0x00000C04u, 0xFC000C08u, 0x00FC0C08u, 0x04FC0C04u, 0x04FC0800u, 0x00FC0804u, 0x04F80804u, 0x04040C04u, 0x04040800u, 0x00040804u, 0x04000804u,
    0xF8080000u, 0xF808FCFCu, 0xF408FC00u, 0xF804FC00u, 0xF8080800u, 0xF80804FCu, 0xF4080400u, 0xF8040400u, 0xFC0404FCu, 0xFC0400F8u, 0xF80400FCu, 0xFC0000FCu, 0xFC0C04FCu, 0xFC0C00F8u, 0xF80C00FCu, 0xFC0800FCu,
    0x08080000u, 0x0808FCFCu, 0x0408FC00u, 0x0804FC00u, 0x08080800u, 0x080804FCu, 0x04080400u, 0x08040400u, 0x0C0404FCu, 0x0C0400F8u, 0x080400FCu, 0x0C0000FCu, 0x0C0C04FCu, 0x0C0C00F8u, 0x080C00FCu, 0x0C0800FCu,
    0x00080008u, 0x0008FC04u, 0xFC08FC08u, 0x0004FC08u, 0x00080808u, 0x00080404u, 0xFC080408u, 0x00040408u, 0x04040404u, 0x04040000u, 0x00040004u, 0x04000004u, 0x040C0404u, 0x040C0000u, 0x000C0004u, 0x04080004u,
    0xF8000008u, 0xF800FC04u, 0xF400FC08u, 0xF8FCFC08u, 0xF8000808u, 0xF8000404u, 0xF4000408u, 0xF8FC0408u, 0xFCFC0404u, 0xFCFC0000u, 0xF8FC0004u, 0xFCF80004u, 0xFC040404u, 0xFC040000u, 0xF8040004u, 0xFC000004u,
    0x08000008u, 0x0800FC04u, 0x0400FC08u, 0x08FCFC08u, 0x08000808u, 0x08000404u, 0x04000408u, 0x08FC0408u, 0x0CFC0404u, 0x0CFC0000u, 0x08FC0004u, 0x0CF80004u, 0x0C040404u, 0x0C040000u, 0x08040004u, 0x0C000004u,
    0x00F80008u, 0x00F8FC04u, 0xFCF8FC08u, 0x00F4FC08u, 0x00F80808u, 0x00F80404u, 0xFCF80408u, 0x00F40408u, 0x04F40404u, 0x04F40000u, 0x00F40004u, 0x04F00004u, 0x04FC0404u, 0x04FC0000u, 0x00FC0004u, 0x04F80004u,
    0x0008F800u, 0x0008F4FCu, 0xFC08F400u, 0x0004F400u, 0x00080000u, 0x0008FCFCu, 0xFC08FC00u, 0x0004FC00u, 0x0404FCFCu, 0x0404F8F8u, 0x0004F8FCu, 0x0400F8FCu, 0x040CFCFCu, 0x040CF8F8u, 0x000CF8FCu, 0x0408F8FCu,
    0xF800F800u, 0xF800F4FCu, 0xF400F400u, 0xF8FCF400u, 0xF8000000u, 0xF800FCFCu, 0xF400FC00u, 0xF8FCFC00u, 0xFCFCFCFCu, 0xFCFCF8F8u, 0xF8FCF8FCu, 0xFCF8F8FCu, 0xFC04FCFCu, 0xFC04F8F8u, 0xF804F8FCu, 0xFC00F8FCu,
    0x0800F800u, 0x0800F4FCu, 0x0400F400u, 0x08FCF400u, 0x08000000u, 0x0800FCFCu, 0x0400FC00u, 0x08FCFC00u, 0x0CFCFCFCu, 0x0CFCF8F8u, 0x08FCF8FCu, 0x0CF8F8FCu, 0x0C04FCFCu, 0x0C04F8F8u, 0x0804F8FCu, 0x0C00F8FCu,
    0x00F8F800u, 0x00F8F4FCu, 0xFCF8F400u, 0x00F4F400u, 0x00F80000u, 0x00F8FCFCu, 0xFCF8FC00u, 0x00F4FC00u, 0x04F4FCFCu, 0x04F4F8F8u, 0x00F4F8FCu, 0x04F0F8FCu, 0x04FCFCFCu, 0x04FCF8F8u, 0x00FCF8FCu, 0x04F8F8FCu,
    0x000008F8u, 0x000004F4u, 0xFC0004F8u, 0x00FC04F8u, 0x000010F8u, 0x00000CF4u, 0xFC000CF8u, 0x00FC0CF8u, 0x04FC0CF4u, 0x04FC08F0u, 0x00FC08F4u, 0x04F808F4u, 0x04040CF4u, 0x040408F0u, 0x000408F4u, 0x040008F4u,
    0x0000F8F8u, 0x0000F4F4u, 0xFC00F4F8u, 0x00FCF4F8u, 0x000000F8u, 0x0000FCF4u, 0xFC00FCF8u, 0x00FCFCF8u, 0x04FCFCF4u, 0x04FCF8F0u, 0x00FCF8F4u, 0x04F8F8F4u, 0x0404FCF4u, 0x0404F8F0u, 0x0004F8F4u, 0x0400F8F4u,
    0x08F80000u, 0x08F8FCFCu, 0x04F8FC00u, 0x08F4FC00u, 0x08F80800u, 0x08F804FCu, 0x04F80400u, 0x08F40400u, 0x0CF404FCu, 0x0CF400F8u, 0x08F400FCu, 0x0CF000FCu, 0x0CFC04FCu, 0x0CFC00F8u, 0x08FC00FCu, 0x0CF800FCu,
    0xF8F80000u, 0xF8F8FCFCu, 0xF4F8FC00u, 0xF8F4FC00u, 0xF8F80800u, 0xF8F804FCu, 0xF4F80400u, 0xF8F40400u, 0xFCF404FCu, 0xFCF400F8u, 0xF8F400FCu, 0xFCF000FCu, 0xFCFC04FCu, 0xFCFC00F8u, 0xF8FC00FCu, 0xFCF800FCu,
    0x00F800F8u, 0x00F8FCF4u, 0xFCF8FCF8u, 0x00F4FCF8u, 0x00F808F8u, 0x00F804F4u, 0xFCF804F8u, 0x00F404F8u, 0x04F404F4u, 0x04F400F0u, 0x00F400F4u, 0x04F000F4u, 0x04FC04F4u, 0x04FC00F0u, 0x00FC00F4u, 0x04F800F4u,
    0x080000F8u, 0x0800FCF4u, 0x0400FCF8u, 0x08FCFCF8u, 0x080008F8u, 0x080004F4u, 0x040004F8u, 0x08FC04F8u, 0x0CFC04F4u, 0x0CFC00F0u, 0x08FC00F4u, 0x0CF800F4u, 0x0C0404F4u, 0x0C0400F0u, 0x080400F4u, 0x0C0000F4u,
    0xF80000F8u, 0xF800FCF4u, 0xF400FCF8u, 0xF8FCFCF8u, 0xF80008F8u, 0xF80004F4u, 0xF40004F8u, 0xF8FC04F8u, 0xFCFC04F4u, 0xFCFC00F0u, 0xF8FC00F4u, 0xFCF800F4u, 0xFC0404F4u, 0xFC0400F0u, 0xF80400F4u, 0xFC0000F4u,
    0x000800F8u, 0x0008FCF4u, 0xFC08FCF8u, 0x0004FCF8u, 0x000808F8u, 0x000804F4u, 0xFC0804F8u, 0x000404F8u, 0x040404F4u, 0x040400F0u, 0x000400F4u, 0x040000F4u, 0x040C04F4u, 0x040C00F0u, 0x000C00F4u, 0x040800F4u,
    0x00F80800u, 0x00F804FCu, 0xFCF80400u, 0x00F40400u, 0x00F81000u, 0x00F80CFCu, 0xFCF80C00u, 0x00F40C00u, 0x04F40CFCu, 0x04F408F8u, 0x00F408FCu, 0x04F008FCu, 0x04FC0CFCu, 0x04FC08F8u, 0x00FC08FCu, 0x04F808FCu,
    0x08000800u, 0x080004FCu, 0x04000400u, 0x08FC0400u, 0x08001000u, 0x08000CFCu, 0x04000C00u, 0x08FC0C00u, 0x0CFC0CFCu, 0x0CFC08F8u, 0x08FC08FCu, 0x0CF808FCu, 0x0C040CFCu, 0x0C0408F8u, 0x080408FCu, 0x0C0008FCu,
    0xF8000800u, 0xF80004FCu, 0xF4000400u, 0xF8FC0400u, 0xF8001000u, 0xF8000CFCu, 0xF4000C00u, 0xF8FC0C00u, 0xFCFC0CFCu, 0xFCFC08F8u, 0xF8FC08FCu, 0xFCF808FCu, 0xFC040CFCu, 0xFC0408F8u, 0xF80408FCu, 0xFC0008FCu,
    0x00080800u, 0x000804FCu, 0xFC080400u, 0x00040400u, 0x00081000u, 0x00080CFCu, 0xFC080C00u, 0x00040C00u, 0x04040CFCu, 0x040408F8u, 0x000408FCu, 0x040008FCu, 0x040C0CFCu, 0x040C08F8u, 0x000C08FCu, 0x040808FCu,
    0x00001000u, 0x00001008u, 0x04041404u, 0xFC041404u, 0x000008F8u, 0x00000800u, 0x04040CFCu, 0xFC040CFCu, 0xF8000800u, 0xF8000808u, 0xFC040C04u, 0xF4040C04u, 0x00F80800u, 0x00F80808u, 0x04FC0C04u, 0xFCFC0C04u,
    0x000000F0u, 0x000000F8u, 0x040404F4u, 0xFC0404F4u, 0x0000F8E8u, 0x0000F8F0u, 0x0404FCECu, 0xFC04FCECu, 0xF800F8F0u, 0xF800F8F8u, 0xFC04FCF4u, 0xF404FCF4u, 0x00F8F8F0u, 0x00F8F8F8u, 0x04FCFCF4u, 0xFCFCFCF4u,
    0x10000000u, 0x10000008u, 0x14040404u, 0x0C040404u, 0x1000F8F8u, 0x1000F800u, 0x1404FCFCu, 0x0C04FCFCu, 0x0800F800u, 0x0800F808u, 0x0C04FC04u, 0x0404FC04u, 0x10F8F800u, 0x10F8F808u, 0x14FCFC04u, 0x0CFCFC04u,
    0x00F00000u, 0x00F00008u, 0x04F40404u, 0xFCF40404u, 0x00F0F8F8u, 0x00F0F800u, 0x04F4FCFCu, 0xFCF4FCFCu, 0xF8F0F800u, 0xF8F0F808u, 0xFCF4FC04u, 0xF4F4FC04u, 0x00E8F800u, 0x00E8F808u, 0x04ECFC04u, 0xFCECFC04u,
    0x08F808F8u, 0x08F80800u, 0x0CFC0CFCu, 0x04FC0CFCu, 0x08F800F0u, 0x08F800F8u, 0x0CFC04F4u, 0x04FC04F4u, 0x00F800F8u, 0x00F80000u, 0x04FC04FCu, 0xFCFC04FCu, 0x08F000F8u, 0x08F00000u, 0x0CF404FCu, 0x04F404FCu,
    0x080808F8u, 0x08080800u, 0x0C0C0CFCu, 0x040C0CFCu, 0x080800F0u, 0x080800F8u, 0x0C0C04F4u, 0x040C04F4u, 0x000800F8u, 0x00080000u, 0x040C04FCu, 0xFC0C04FCu, 0x080000F8u, 0x08000000u, 0x0C0404FCu, 0x040404FCu,
    0xF8F808F8u, 0xF8F80800u, 0xFCFC0CFCu, 0xF4FC0CFCu, 0xF8F800F0u, 0xF8F800F8u, 0xFCFC04F4u, 0xF4FC04F4u, 0xF0F800F8u, 0xF0F80000u, 0xF4FC04FCu, 0xECFC04FCu, 0xF8F000F8u, 0xF8F00000u, 0xFCF404FCu, 0xF4F404FCu,
    0xF80808F8u, 0xF8080800u, 0xFC0C0CFCu, 0xF40C0CFCu, 0xF80800F0u, 0xF80800F8u, 0xFC0C04F4u, 0xF40C04F4u, 0xF00800F8u, 0xF0080000u, 0xF40C04FCu, 0xEC0C04FCu, 0xF80000F8u, 0xF8000000u, 0xFC0404FCu, 0xF40404FCu,
    0x08F80808u, 0x08F80810u, 0x0CFC0C0Cu, 0x04FC0C0Cu, 0x08F80000u, 0x08F80008u, 0x0CFC0404u, 0x04FC0404u, 0x00F80008u, 0x00F80010u, 0x04FC040Cu, 0xFCFC040Cu, 0x08F00008u, 0x08F00010u, 0x0CF4040Cu, 0x04F4040Cu,
    0x08080808u, 0x08080810u, 0x0C0C0C0Cu, 0x040C0C0Cu, 0x08080000u, 0x08080008u, 0x0C0C0404u, 0x040C0404u, 0x00080008u, 0x00080010u, 0x040C040Cu, 0xFC0C040Cu, 0x08000008u, 0x08000010u, 0x0C04040Cu, 0x0404040Cu,
    0xF8F80808u, 0xF8F80810u, 0xFCFC0C0Cu, 0xF4FC0C0Cu, 0xF8F80000u, 0xF8F80008u, 0xFCFC0404u, 0xF4FC0404u, 0xF0F80008u, 0xF0F80010u, 0xF4FC040Cu, 0xECFC040Cu, 0xF8F00008u, 0xF8F00010u, 0xFCF4040Cu, 0xF4F4040Cu,
    0xF8080808u, 0xF8080810u, 0xFC0C0C0Cu, 0xF40C0C0Cu, 0xF8080000u, 0xF8080008u, 0xFC0C0404u, 0xF40C0404u, 0xF0080008u, 0xF0080010u, 0xF40C040Cu, 0xEC0C040Cu, 0xF8000008u, 0xF8000010u, 0xFC04040Cu, 0xF404040Cu,
    0x0000F000u, 0x0000F008u, 0x0404F404u, 0xFC04F404u, 0x0000E8F8u, 0x0000E800u, 0x0404ECFCu, 0xFC04ECFCu, 0xF800E800u, 0xF800E808u, 0xFC04EC04u, 0xF404EC04u, 0x00F8E800u, 0x00F8E808u, 0x04FCEC04u, 0xFCFCEC04u,
    0x00000010u, 0x00000018u, 0x04040414u, 0xFC040414u, 0x0000F808u, 0x0000F810u, 0x0404FC0Cu, 0xFC04FC0Cu, 0xF800F810u, 0xF800F818u, 0xFC04FC14u, 0xF404FC14u, 0x00F8F810u, 0x00F8F818u, 0x04FCFC14u, 0xFCFCFC14u,
    0xF0000000u, 0xF0000008u, 0xF4040404u, 0xEC040404u, 0xF000F8F8u, 0xF000F800u, 0xF404FCFCu, 0xEC04FCFCu, 0xE800F800u, 0xE800F808u, 0xEC04FC04u, 0xE404FC04u, 0xF0F8F800u, 0xF0F8F808u, 0xF4FCFC04u, 0xECFCFC04u,
    0x00100000u, 0x00100008u, 0x04140404u, 0xFC140404u, 0x0010F8F8u, 0x0010F800u, 0x0414FCFCu, 0xFC14FCFCu, 0xF810F800u, 0xF810F808u, 0xFC14FC04u, 0xF414FC04u, 0x0008F800u, 0x0008F808u, 0x040CFC04u, 0xFC0CFC04u,
    0xF808F808u, 0xF808F810u, 0xFC0CFC0Cu, 0xF40CFC0Cu, 0xF808F000u, 0xF808F008u, 0xFC0CF404u, 0xF40CF404u, 0xF008F008u, 0xF008F010u, 0xF40CF40Cu, 0xEC0CF40Cu, 0xF800F008u, 0xF800F010u, 0xFC04F40Cu, 0xF404F40Cu,
    0xF8F8F808u, 0xF8F8F810u, 0xFCFCFC0Cu, 0xF4FCFC0Cu, 0xF8F8F000u, 0xF8F8F008u, 0xFCFCF404u, 0xF4FCF404u, 0xF0F8F008u, 0xF0F8F010u, 0xF4FCF40Cu, 0xECFCF40Cu, 0xF8F0F008u, 0xF8F0F010u, 0xFCF4F40Cu, 0xF4F4F40Cu,
    0x0808F808u, 0x0808F810u, 0x0C0CFC0Cu, 0x040CFC0Cu, 0x0808F000u, 0x0808F008u, 0x0C0CF404u, 0x040CF404u, 0x0008F008u, 0x0008F010u, 0x040CF40Cu, 0xFC0CF40Cu, 0x0800F008u, 0x0800F010u, 0x0C04F40Cu, 0x0404F40Cu,
    0x08F8F808u, 0x08F8F810u, 0x0CFCFC0Cu, 0x04FCFC0Cu, 0x08F8F000u, 0x08F8F008u, 0x0CFCF404u, 0x04FCF404u, 0x00F8F008u, 0x00F8F010u, 0x04FCF40Cu, 0xFCFCF40Cu, 0x08F0F008u, 0x08F0F010u, 0x0CF4F40Cu, 0x04F4F40Cu,
    0xF808F8F8u, 0xF808F800u, 0xFC0CFCFCu, 0xF40CFCFCu, 0xF808F0F0u, 0xF808F0F8u, 0xFC0CF4F4u, 0xF40CF4F4u, 0xF008F0F8u, 0xF008F000u, 0xF40CF4FCu, 0xEC0CF4FCu, 0xF800F0F8u, 0xF800F000u, 0xFC04F4FCu, 0xF404F4FCu,
    0xF8F8F8F8u, 0xF8F8F800u, 0xFCFCFCFCu, 0xF4FCFCFCu, 0xF8F8F0F0u, 0xF8F8F0F8u, 0xFCFCF4F4u, 0xF4FCF4F4u, 0xF0F8F0F8u, 0xF0F8F000u, 0xF4FCF4FCu, 0xECFCF4FCu, 0xF8F0F0F8u, 0xF8F0F000u, 0xFCF4F4FCu, 0xF4F4F4FCu,
    0x0808F8F8u, 0x0808F800u, 0x0C0CFCFCu, 0x040CFCFCu, 0x0808F0F0u, 0x0808F0F8u, 0x0C0CF4F4u, 0x040CF4F4u, 0x0008F0F8u, 0x0008F000u, 0x040CF4FCu, 0xFC0CF4FCu, 0x0800F0F8u, 0x0800F000u, 0x0C04F4FCu, 0x0404F4FCu,
    0x08F8F8F8u, 0x08F8F800u, 0x0CFCFCFCu, 0x04FCFCFCu, 0x08F8F0F0u, 0x08F8F0F8u, 0x0CFCF4F4u, 0x04FCF4F4u, 0x00F8F0F8u, 0x00F8F000u, 0x04FCF4FCu, 0xFCFCF4FCu, 0x08F0F0F8u, 0x08F0F000u, 0x0CF4F4FCu, 0x04F4F4FCu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

__device__ __align__(16) const uint32_t ETWIST_BASE_T2_I8X4[784] = {
    0x00000400u, 0x00000402u, 0x01010501u, 0xFF010501u, 0x000002FEu, 0x00000200u, 0x010103FFu, 0xFF0103FFu, 0xFE000200u, 0xFE000202u, 0xFF010301u, 0xFD010301u, 0x00FE0200u, 0x00FE0202u, 0x01FF0301u, 0xFFFF0301u,
    0x000000FCu, 0x000000FEu, 0x010101FDu, 0xFF0101FDu, 0x0000FEFAu, 0x0000FEFCu, 0x0101FFFBu, 0xFF01FFFBu, 0xFE00FEFCu, 0xFE00FEFEu, 0xFF01FFFDu, 0xFD01FFFDu, 0x00FEFEFCu, 0x00FEFEFEu, 0x01FFFFFDu, 0xFFFFFFFDu,
    0x04000000u, 0x04000002u, 0x05010101u, 0x03010101u, 0x0400FEFEu, 0x0400FE00u, 0x0501FFFFu, 0x0301FFFFu, 0x0200FE00u, 0x0200FE02u, 0x0301FF01u, 0x0101FF01u, 0x04FEFE00u, 0x04FEFE02u, 0x05FFFF01u, 0x03FFFF01u,
    0x00FC0000u, 0x00FC0002u, 0x01FD0101u, 0xFFFD0101u, 0x00FCFEFEu, 0x00FCFE00u, 0x01FDFFFFu, 0xFFFDFFFFu, 0xFEFCFE00u, 0xFEFCFE02u, 0xFFFDFF01u, 0xFDFDFF01u, 0x00FAFE00u, 0x00FAFE02u, 0x01FBFF01u, 0xFFFBFF01u,
    0x02FE02FEu, 0x02FE0200u, 0x03FF03FFu, 0x01FF03FFu, 0x02FE00FCu, 0x02FE00FEu, 0x03FF01FDu, 0x01FF01FDu, 0x00FE00FEu, 0x00FE0000u, 0x01FF01FFu, 0xFFFF01FFu, 0x02FC00FEu, 0x02FC0000u, 0x03FD01FFu, 0x01FD01FFu,
    0x020202FEu, 0x02020200u, 0x030303FFu, 0x010303FFu, 0x020200FCu, 0x020200FEu, 0x030301FDu, 0x010301FDu, 0x000200FEu, 0x00020000u, 0x010301FFu, 0xFF0301FFu, 0x020000FEu, 0x02000000u, 0x030101FFu, 0x010101FFu,
    0xFEFE02FEu, 0xFEFE0200u, 0xFFFF03FFu, 0xFDFF03FFu, 0xFEFE00FCu, 0xFEFE00FEu, 0xFFFF01FDu, 0xFDFF01FDu, 0xFCFE00FEu, 0xFCFE0000u, 0xFDFF01FFu, 0xFBFF01FFu, 0xFEFC00FEu, 0xFEFC0000u, 0xFFFD01FFu, 0xFDFD01FFu,
    0xFE0202FEu, 0xFE020200u, 0xFF0303FFu, 0xFD0303FFu, 0xFE0200FCu, 0xFE0200FEu, 0xFF0301FDu, 0xFD0301FDu, 0xFC0200FEu, 0xFC020000u, 0xFD0301FFu, 0xFB0301FFu, 0xFE0000FEu, 0xFE000000u, 0xFF0101FFu, 0xFD0101FFu,
    0x02FE0202u, 0x02FE0204u, 0x03FF0303u, 0x01FF0303u, 0x02FE0000u, 0x02FE0002u, 0x03FF0101u, 0x01FF0101u, 0x00FE0002u, 0x00FE0004u, 0x01FF0103u, 0xFFFF0103u, 0x02FC0002u, 0x02FC0004u, 0x03FD0103u, 0x01FD0103u,
    0x02020202u, 0x02020204u, 0x03030303u, 0x01030303u, 0x02020000u, 0x02020002u, 0x03030101u, 0x01030101u, 0x00020002u, 0x00020004u, 0x01030103u, 0xFF030103u, 0x02000002u, 0x02000004u, 0x03010103u, 0x01010103u,
    0xFEFE0202u, 0xFEFE0204u, 0xFFFF0303u, 0xFDFF0303u, 0xFEFE0000u, 0xFEFE0002u, 0xFFFF0101u, 0xFDFF0101u, 0xFCFE0002u, 0xFCFE0004u, 0xFDFF0103u, 0xFBFF0103u, 0xFEFC0002u, 0xFEFC0004u, 0xFFFD0103u, 0xFDFD0103u,
    0xFE020202u, 0xFE020204u, 0xFF030303u, 0xFD030303u, 0xFE020000u, 0xFE020002u, 0xFF030101u, 0xFD030101u, 0xFC020002u, 0xFC020004u, 0xFD030103u, 0xFB030103u, 0xFE000002u, 0xFE000004u, 0xFF010103u, 0xFD010103u,
    0x0000FC00u, 0x0000FC02u, 0x0101FD01u, 0xFF01FD01u, 0x0000FAFEu, 0x0000FA00u, 0x0101FBFFu, 0xFF01FBFFu, 0xFE00FA00u, 0xFE00FA02u, 0xFF01FB01u, 0xFD01FB01u, 0x00FEFA00u, 0x00FEFA02u, 0x01FFFB01u, 0xFFFFFB01u,
    0x00000004u, 0x00000006u, 0x01010105u, 0xFF010105u, 0x0000FE02u, 0x0000FE04u, 0x0101FF03u, 0xFF01FF03u, 0xFE00FE04u, 0xFE00FE06u, 0xFF01FF05u, 0xFD01FF05u, 0x00FEFE04u, 0x00FEFE06u, 0x01FFFF05u, 0xFFFFFF05u,
    0xFC000000u, 0xFC000002u, 0xFD010101u, 0xFB010101u, 0xFC00FEFEu, 0xFC00FE00u, 0xFD01FFFFu, 0xFB01FFFFu, 0xFA00FE00u, 0xFA00FE02u, 0xFB01FF01u, 0xF901FF01u, 0xFCFEFE00u, 0xFCFEFE02u, 0xFDFFFF01u, 0xFBFFFF01u,
    0x00040000u, 0x00040002u, 0x01050101u, 0xFF050101u, 0x0004FEFEu, 0x0004FE00u, 0x0105FFFFu, 0xFF05FFFFu, 0xFE04FE00u, 0xFE04FE02u, 0xFF05FF01u, 0xFD05FF01u, 0x0002FE00u, 0x0002FE02u, 0x0103FF01u, 0xFF03FF01u,
    0xFE02FE02u, 0xFE02FE04u, 0xFF03FF03u, 0xFD03FF03u, 0xFE02FC00u, 0xFE02FC02u, 0xFF03FD01u, 0xFD03FD01u, 0xFC02FC02u, 0xFC02FC04u, 0xFD03FD03u, 0xFB03FD03u, 0xFE00FC02u, 0xFE00FC04u, 0xFF01FD03u, 0xFD01FD03u,
    0xFEFEFE02u, 0xFEFEFE04u, 0xFFFFFF03u, 0xFDFFFF03u, 0xFEFEFC00u, 0xFEFEFC02u, 0xFFFFFD01u, 0xFDFFFD01u, 0xFCFEFC02u, 0xFCFEFC04u, 0xFDFFFD03u, 0xFBFFFD03u, 0xFEFCFC02u, 0xFEFCFC04u, 0xFFFDFD03u, 0xFDFDFD03u,
    0x0202FE02u, 0x0202FE04u, 0x0303FF03u, 0x0103FF03u, 0x0202FC00u, 0x0202FC02u, 0x0303FD01u, 0x0103FD01u, 0x0002FC02u, 0x0002FC04u, 0x0103FD03u, 0xFF03FD03u, 0x0200FC02u, 0x0200FC04u, 0x0301FD03u, 0x0101FD03u,
    0x02FEFE02u, 0x02FEFE04u, 0x03FFFF03u, 0x01FFFF03u, 0x02FEFC00u, 0x02FEFC02u, 0x03FFFD01u, 0x01FFFD01u, 0x00FEFC02u, 0x00FEFC04u, 0x01FFFD03u, 0xFFFFFD03u, 0x02FCFC02u, 0x02FCFC04u, 0x03FDFD03u, 0x01FDFD03u,
    0xFE02FEFEu, 0xFE02FE00u, 0xFF03FFFFu, 0xFD03FFFFu, 0xFE02FCFCu, 0xFE02FCFEu, 0xFF03FDFDu, 0xFD03FDFDu, 0xFC02FCFEu, 0xFC02FC00u, 0xFD03FDFFu, 0xFB03FDFFu, 0xFE00FCFEu, 0xFE00FC00u, 0xFF01FDFFu, 0xFD01FDFFu,
    0xFEFEFEFEu, 0xFEFEFE00u, 0xFFFFFFFFu, 0xFDFFFFFFu, 0xFEFEFCFCu, 0xFEFEFCFEu, 0xFFFFFDFDu, 0xFDFFFDFDu, 0xFCFEFCFEu, 0xFCFEFC00u, 0xFDFFFDFFu, 0xFBFFFDFFu, 0xFEFCFCFEu, 0xFEFCFC00u, 0xFFFDFDFFu, 0xFDFDFDFFu,
    0x0202FEFEu, 0x0202FE00u, 0x0303FFFFu, 0x0103FFFFu, 0x0202FCFCu, 0x0202FCFEu, 0x0303FDFDu, 0x0103FDFDu, 0x0002FCFEu, 0x0002FC00u, 0x0103FDFFu, 0xFF03FDFFu, 0x0200FCFEu, 0x0200FC00u, 0x0301FDFFu, 0x0101FDFFu,
    0x02FEFEFEu, 0x02FEFE00u, 0x03FFFFFFu, 0x01FFFFFFu, 0x02FEFCFCu, 0x02FEFCFEu, 0x03FFFDFDu, 0x01FFFDFDu, 0x00FEFCFEu, 0x00FEFC00u, 0x01FFFDFFu, 0xFFFFFDFFu, 0x02FCFCFEu, 0x02FCFC00u, 0x03FDFDFFu, 0x01FDFDFFu,
    0x0000FC04u, 0x0000FA02u, 0xFE00FA04u, 0x00FEFA04u, 0x00000004u, 0x0000FE02u, 0xFE00FE04u, 0x00FEFE04u, 0x02FEFE02u, 0x02FEFC00u, 0x00FEFC02u, 0x02FCFC02u, 0x0202FE02u, 0x0202FC00u, 0x0002FC02u, 0x0200FC02u,
    0x00000404u, 0x00000202u, 0xFE000204u, 0x00FE0204u, 0x00000804u, 0x00000602u, 0xFE000604u, 0x00FE0604u, 0x02FE0602u, 0x02FE0400u, 0x00FE0402u, 0x02FC0402u, 0x02020602u, 0x02020400u, 0x00020402u, 0x02000402u,
    0xFC040000u, 0xFC04FEFEu, 0xFA04FE00u, 0xFC02FE00u, 0xFC040400u, 0xFC0402FEu, 0xFA040200u, 0xFC020200u, 0xFE0202FEu, 0xFE0200FCu, 0xFC0200FEu, 0xFE0000FEu, 0xFE0602FEu, 0xFE0600FCu, 0xFC0600FEu, 0xFE0400FEu,
    0x04040000u, 0x0404FEFEu, 0x0204FE00u, 0x0402FE00u, 0x04040400u, 0x040402FEu, 0x02040200u, 0x04020200u, 0x060202FEu, 0x060200FCu, 0x040200FEu, 0x060000FEu, 0x060602FEu, 0x060600FCu, 0x040600FEu, 0x060400FEu,
    0x00040004u, 0x0004FE02u, 0xFE04FE04u, 0x0002FE04u, 0x00040404u, 0x00040202u, 0xFE040204u, 0x00020204u, 0x02020202u, 0x02020000u, 0x00020002u, 0x02000002u, 0x02060202u, 0x02060000u, 0x00060002u, 0x02040002u,
    0xFC000004u, 0xFC00FE02u, 0xFA00FE04u, 0xFCFEFE04u, 0xFC000404u, 0xFC000202u, 0xFA000204u, 0xFCFE0204u, 0xFEFE0202u, 0xFEFE0000u, 0xFCFE0002u, 0xFEFC0002u, 0xFE020202u, 0xFE020000u, 0xFC020002u, 0xFE000002u,
    0x04000004u, 0x0400FE02u, 0x0200FE04u, 0x04FEFE04u, 0x04000404u, 0x04000202u, 0x02000204u, 0x04FE0204u, 0x06FE0202u, 0x06FE0000u, 0x04FE0002u, 0x06FC0002u, 0x06020202u, 0x06020000u, 0x04020002u, 0x06000002u,
    0x00FC0004u, 0x00FCFE02u, 0xFEFCFE04u, 0x00FAFE04u, 0x00FC0404u, 0x00FC0202u, 0xFEFC0204u, 0x00FA0204u, 0x02FA0202u, 0x02FA0000u, 0x00FA0002u, 0x02F80002u, 0x02FE0202u, 0x02FE0000u, 0x00FE0002u, 0x02FC0002u,
    0x0004FC00u, 0x0004FAFEu, 0xFE04FA00u, 0x0002FA00u, 0x00040000u, 0x0004FEFEu, 0xFE04FE00u, 0x0002FE00u, 0x0202FEFEu, 0x0202FCFCu, 0x0002FCFEu, 0x0200FCFEu, 0x0206FEFEu, 0x0206FCFCu, 0x0006FCFEu, 0x0204FCFEu,
    0xFC00FC00u, 0xFC00FAFEu, 0xFA00FA00u, 0xFCFEFA00u, 0xFC000000u, 0xFC00FEFEu, 0xFA00FE00u, 0xFCFEFE00u, 0xFEFEFEFEu, 0xFEFEFCFCu, 0xFCFEFCFEu, 0xFEFCFCFEu, 0xFE02FEFEu, 0xFE02FCFCu, 0xFC02FCFEu, 0xFE00FCFEu,
    0x0400FC00u, 0x0400FAFEu, 0x0200FA00u, 0x04FEFA00u, 0x04000000u, 0x0400FEFEu, 0x0200FE00u, 0x04FEFE00u, 0x06FEFEFEu, 0x06FEFCFCu, 0x04FEFCFEu, 0x06FCFCFEu, 0x0602FEFEu, 0x0602FCFCu, 0x0402FCFEu, 0x0600FCFEu,
    0x00FCFC00u, 0x00FCFAFEu, 0xFEFCFA00u, 0x00FAFA00u, 0x00FC0000u, 0x00FCFEFEu, 0xFEFCFE00u, 0x00FAFE00u, 0x02FAFEFEu, 0x02FAFCFCu, 0x00FAFCFEu, 0x02F8FCFEu, 0x02FEFEFEu, 0x02FEFCFCu, 0x00FEFCFEu, 0x02FCFCFEu,
    0x000004FCu, 0x000002FAu, 0xFE0002FCu, 0x00FE02FCu, 0x000008FCu, 0x000006FAu, 0xFE0006FCu, 0x00FE06FCu, 0x02FE06FAu, 0x02FE04F8u, 0x00FE04FAu, 0x02FC04FAu, 0x020206FAu, 0x020204F8u, 0x000204FAu, 0x020004FAu,
    0x0000FCFCu, 0x0000FAFAu, 0xFE00FAFCu, 0x00FEFAFCu, 0x000000FCu, 0x0000FEFAu, 0xFE00FEFCu, 0x00FEFEFCu, 0x02FEFEFAu, 0x02FEFCF8u, 0x00FEFCFAu, 0x02FCFCFAu, 0x0202FEFAu, 0x0202FCF8u, 0x0002FCFAu, 0x0200FCFAu,
    0x04FC0000u, 0x04FCFEFEu, 0x02FCFE00u, 0x04FAFE00u, 0x04FC0400u, 0x04FC02FEu, 0x02FC0200u, 0x04FA0200u, 0x06FA02FEu, 0x06FA00FCu, 0x04FA00FEu, 0x06F800FEu, 0x06FE02FEu, 0x06FE00FCu, 0x04FE00FEu, 0x06FC00FEu,
    0xFCFC0000u, 0xFCFCFEFEu, 0xFAFCFE00u, 0xFCFAFE00u, 0xFCFC0400u, 0xFCFC02FEu, 0xFAFC0200u, 0xFCFA0200u, 0xFEFA02FEu, 0xFEFA00FCu, 0xFCFA00FEu, 0xFEF800FEu, 0xFEFE02FEu, 0xFEFE00FCu, 0xFCFE00FEu, 0xFEFC00FEu,
    0x00FC00FCu, 0x00FCFEFAu, 0xFEFCFEFCu, 0x00FAFEFCu, 0x00FC04FCu, 0x00FC02FAu, 0xFEFC02FCu, 0x00FA02FCu, 0x02FA02FAu, 0x02FA00F8u, 0x00FA00FAu, 0x02F800FAu, 0x02FE02FAu, 0x02FE00F8u, 0x00FE00FAu, 0x02FC00FAu,
    0x040000FCu, 0x0400FEFAu, 0x0200FEFCu, 0x04FEFEFCu, 0x040004FCu, 0x040002FAu, 0x020002FCu, 0x04FE02FCu, 0x06FE02FAu, 0x06FE00F8u, 0x04FE00FAu, 0x06FC00FAu, 0x060202FAu, 0x060200F8u, 0x040200FAu, 0x060000FAu,
    0xFC0000FCu, 0xFC00FEFAu, 0xFA00FEFCu, 0xFCFEFEFCu, 0xFC0004FCu, 0xFC0002FAu, 0xFA0002FCu, 0xFCFE02FCu, 0xFEFE02FAu, 0xFEFE00F8u, 0xFCFE00FAu, 0xFEFC00FAu, 0xFE0202FAu, 0xFE0200F8u, 0xFC0200FAu, 0xFE0000FAu,
    0x000400FCu, 0x0004FEFAu, 0xFE04FEFCu, 0x0002FEFCu, 0x000404FCu, 0x000402FAu, 0xFE0402FCu, 0x000202FCu, 0x020202FAu, 0x020200F8u, 0x000200FAu, 0x020000FAu, 0x020602FAu, 0x020600F8u, 0x000600FAu, 0x020400FAu,
    0x00FC0400u, 0x00FC02FEu, 0xFEFC0200u, 0x00FA0200u, 0x00FC0800u, 0x00FC06FEu, 0xFEFC0600u, 0x00FA0600u, 0x02FA06FEu, 0x02FA04FCu, 0x00FA04FEu, 0x02F804FEu, 0x02FE06FEu, 0x02FE04FCu, 0x00FE04FEu, 0x02FC04FEu,
    0x04000400u, 0x040002FEu, 0x02000200u, 0x04FE0200u, 0x04000800u, 0x040006FEu, 0x02000600u, 0x04FE0600u, 0x06FE06FEu, 0x06FE04FCu, 0x04FE04FEu, 0x06FC04FEu, 0x060206FEu, 0x060204FCu, 0x040204FEu, 0x060004FEu,
    0xFC000400u, 0xFC0002FEu, 0xFA000200u, 0xFCFE0200u, 0xFC000800u, 0xFC0006FEu, 0xFA000600u, 0xFCFE0600u, 0xFEFE06FEu, 0xFEFE04FCu, 0xFCFE04FEu, 0xFEFC04FEu, 0xFE0206FEu, 0xFE0204FCu, 0xFC0204FEu, 0xFE0004FEu,
    0x00040400u, 0x000402FEu, 0xFE040200u, 0x00020200u, 0x00040800u, 0x000406FEu, 0xFE040600u, 0x00020600u, 0x020206FEu, 0x020204FCu, 0x000204FEu, 0x020004FEu, 0x020606FEu, 0x020604FCu, 0x000604FEu, 0x020404FEu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

__device__ __align__(16) const uint32_t ETWIST_BASE_T3_I8X4[3136] = {
    0x0000FC04u, 0x0000FC06u, 0x0101FD05u, 0xFF01FD05u, 0x0000FA02u, 0x0000FA04u, 0x0101FB03u, 0xFF01FB03u, 0xFE00FA04u, 0xFE00FA06u, 0xFF01FB05u, 0xFD01FB05u, 0x00FEFA04u, 0x00FEFA06u, 0x01FFFB05u, 0xFFFFFB05u,
    0x00000004u, 0x00000006u, 0x01010105u, 0xFF010105u, 0x0000FE02u, 0x0000FE04u, 0x0101FF03u, 0xFF01FF03u, 0xFE00FE04u, 0xFE00FE06u, 0xFF01FF05u, 0xFD01FF05u, 0x00FEFE04u, 0x00FEFE06u, 0x01FFFF05u, 0xFFFFFF05u,
    0x02FEFE02u, 0x02FEFE04u, 0x03FFFF03u, 0x01FFFF03u, 0x02FEFC00u, 0x02FEFC02u, 0x03FFFD01u, 0x01FFFD01u, 0x00FEFC02u, 0x00FEFC04u, 0x01FFFD03u, 0xFFFFFD03u, 0x02FCFC02u, 0x02FCFC04u, 0x03FDFD03u, 0x01FDFD03u,
    0x0202FE02u, 0x0202FE04u, 0x0303FF03u, 0x0103FF03u, 0x0202FC00u, 0x0202FC02u, 0x0303FD01u, 0x0103FD01u, 0x0002FC02u, 0x0002FC04u, 0x0103FD03u, 0xFF03FD03u, 0x0200FC02u, 0x0200FC04u, 0x0301FD03u, 0x0101FD03u,
    0x00000404u, 0x00000406u, 0x01010505u, 0xFF010505u, 0x00000202u, 0x00000204u, 0x01010303u, 0xFF010303u, 0xFE000204u, 0xFE000206u, 0xFF010305u, 0xFD010305u, 0x00FE0204u, 0x00FE0206u, 0x01FF0305u, 0xFFFF0305u,
    0x00000804u, 0x00000806u, 0x01010905u, 0xFF010905u, 0x00000602u, 0x00000604u, 0x01010703u, 0xFF010703u, 0xFE000604u, 0xFE000606u, 0xFF010705u, 0xFD010705u, 0x00FE0604u, 0x00FE0606u, 0x01FF0705u, 0xFFFF0705u,
    0x02FE0602u, 0x02FE0604u, 0x03FF0703u, 0x01FF0703u, 0x02FE0400u, 0x02FE0402u, 0x03FF0501u, 0x01FF0501u, 0x00FE0402u, 0x00FE0404u, 0x01FF0503u, 0xFFFF0503u, 0x02FC0402u, 0x02FC0404u, 0x03FD0503u, 0x01FD0503u,
    0x02020602u, 0x02020604u, 0x03030703u, 0x01030703u, 0x02020400u, 0x02020402u, 0x03030501u, 0x01030501u, 0x00020402u, 0x00020404u, 0x01030503u, 0xFF030503u, 0x02000402u, 0x02000404u, 0x03010503u, 0x01010503u,
    0xFC040000u, 0xFC040002u, 0xFD050101u, 0xFB050101u, 0xFC04FEFEu, 0xFC04FE00u, 0xFD05FFFFu, 0xFB05FFFFu, 0xFA04FE00u, 0xFA04FE02u, 0xFB05FF01u, 0xF905FF01u, 0xFC02FE00u, 0xFC02FE02u, 0xFD03FF01u, 0xFB03FF01u,
    0xFC040400u, 0xFC040402u, 0xFD050501u, 0xFB050501u, 0xFC0402FEu, 0xFC040200u, 0xFD0503FFu, 0xFB0503FFu, 0xFA040200u, 0xFA040202u, 0xFB050301u, 0xF9050301u, 0xFC020200u, 0xFC020202u, 0xFD030301u, 0xFB030301u,
    0xFE0202FEu, 0xFE020200u, 0xFF0303FFu, 0xFD0303FFu, 0xFE0200FCu, 0xFE0200FEu, 0xFF0301FDu, 0xFD0301FDu, 0xFC0200FEu, 0xFC020000u, 0xFD0301FFu, 0xFB0301FFu, 0xFE0000FEu, 0xFE000000u, 0xFF0101FFu, 0xFD0101FFu,
    0xFE0602FEu, 0xFE060200u, 0xFF0703FFu, 0xFD0703FFu, 0xFE0600FCu, 0xFE0600FEu, 0xFF0701FDu, 0xFD0701FDu, 0xFC0600FEu, 0xFC060000u, 0xFD0701FFu, 0xFB0701FFu, 0xFE0400FEu, 0xFE040000u, 0xFF0501FFu, 0xFD0501FFu,
    0x04040000u, 0x04040002u, 0x05050101u, 0x03050101u, 0x0404FEFEu, 0x0404FE00u, 0x0505FFFFu, 0x0305FFFFu, 0x0204FE00u, 0x0204FE02u, 0x0305FF01u, 0x0105FF01u, 0x0402FE00u, 0x0402FE02u, 0x0503FF01u, 0x0303FF01u,
    0x04040400u, 0x04040402u, 0x05050501u, 0x03050501u, 0x040402FEu, 0x04040200u, 0x050503FFu, 0x030503FFu, 0x02040200u, 0x02040202u, 0x03050301u, 0x01050301u, 0x04020200u, 0x04020202u, 0x05030301u, 0x03030301u,
    0x060202FEu, 0x06020200u, 0x070303FFu, 0x050303FFu, 0x060200FCu, 0x060200FEu, 0x070301FDu, 0x050301FDu, 0x040200FEu, 0x04020000u, 0x050301FFu, 0x030301FFu, 0x060000FEu, 0x06000000u, 0x070101FFu, 0x050101FFu,
    0x060602FEu, 0x06060200u, 0x070703FFu, 0x050703FFu, 0x060600FCu, 0x060600FEu, 0x070701FDu, 0x050701FDu, 0x040600FEu, 0x04060000u, 0x050701FFu, 0x030701FFu, 0x060400FEu, 0x06040000u, 0x070501FFu, 0x050501FFu,
    0x00040004u, 0x00040006u, 0x01050105u, 0xFF050105u, 0x0004FE02u, 0x0004FE04u, 0x0105FF03u, 0xFF05FF03u, 0xFE04FE04u, 0xFE04FE06u, 0xFF05FF05u, 0xFD05FF05u, 0x0002FE04u, 0x0002FE06u, 0x0103FF05u, 0xFF03FF05u,
    0x00040404u, 0x00040406u, 0x01050505u, 0xFF050505u, 0x00040202u, 0x00040204u, 0x01050303u, 0xFF050303u, 0xFE040204u, 0xFE040206u, 0xFF050305u, 0xFD050305u, 0x00020204u, 0x00020206u, 0x01030305u, 0xFF030305u,
    0x02020202u, 0x02020204u, 0x03030303u, 0x01030303u, 0x02020000u, 0x02020002u, 0x03030101u, 0x01030101u, 0x00020002u, 0x00020004u, 0x01030103u, 0xFF030103u, 0x02000002u, 0x02000004u, 0x03010103u, 0x01010103u,
    0x02060202u, 0x02060204u, 0x03070303u, 0x01070303u, 0x02060000u, 0x02060002u, 0x03070101u, 0x01070101u, 0x00060002u, 0x00060004u, 0x01070103u, 0xFF070103u, 0x02040002u, 0x02040004u, 0x03050103u, 0x01050103u,
    0xFC000004u, 0xFC000006u, 0xFD010105u, 0xFB010105u, 0xFC00FE02u, 0xFC00FE04u, 0xFD01FF03u, 0xFB01FF03u, 0xFA00FE04u, 0xFA00FE06u, 0xFB01FF05u, 0xF901FF05u, 0xFCFEFE04u, 0xFCFEFE06u, 0xFDFFFF05u, 0xFBFFFF05u,
    0xFC000404u, 0xFC000406u, 0xFD010505u, 0xFB010505u, 0xFC000202u, 0xFC000204u, 0xFD010303u, 0xFB010303u, 0xFA000204u, 0xFA000206u, 0xFB010305u, 0xF9010305u, 0xFCFE0204u, 0xFCFE0206u, 0xFDFF0305u, 0xFBFF0305u,
    0xFEFE0202u, 0xFEFE0204u, 0xFFFF0303u, 0xFDFF0303u, 0xFEFE0000u, 0xFEFE0002u, 0xFFFF0101u, 0xFDFF0101u, 0xFCFE0002u, 0xFCFE0004u, 0xFDFF0103u, 0xFBFF0103u, 0xFEFC0002u, 0xFEFC0004u, 0xFFFD0103u, 0xFDFD0103u,
    0xFE020202u, 0xFE020204u, 0xFF030303u, 0xFD030303u, 0xFE020000u, 0xFE020002u, 0xFF030101u, 0xFD030101u, 0xFC020002u, 0xFC020004u, 0xFD030103u, 0xFB030103u, 0xFE000002u, 0xFE000004u, 0xFF010103u, 0xFD010103u,
    0x04000004u, 0x04000006u, 0x05010105u, 0x03010105u, 0x0400FE02u, 0x0400FE04u, 0x0501FF03u, 0x0301FF03u, 0x0200FE04u, 0x0200FE06u, 0x0301FF05u, 0x0101FF05u, 0x04FEFE04u, 0x04FEFE06u, 0x05FFFF05u, 0x03FFFF05u,
    0x04000404u, 0x04000406u, 0x05010505u, 0x03010505u, 0x04000202u, 0x04000204u, 0x05010303u, 0x03010303u, 0x02000204u, 0x02000206u, 0x03010305u, 0x01010305u, 0x04FE0204u, 0x04FE0206u, 0x05FF0305u, 0x03FF0305u,
    0x06FE0202u, 0x06FE0204u, 0x07FF0303u, 0x05FF0303u, 0x06FE0000u, 0x06FE0002u, 0x07FF0101u, 0x05FF0101u, 0x04FE0002u, 0x04FE0004u, 0x05FF0103u, 0x03FF0103u, 0x06FC0002u, 0x06FC0004u, 0x07FD0103u, 0x05FD0103u,
    0x06020202u, 0x06020204u, 0x07030303u, 0x05030303u, 0x06020000u, 0x06020002u, 0x07030101u, 0x05030101u, 0x04020002u, 0x04020004u, 0x05030103u, 0x03030103u, 0x06000002u, 0x06000004u, 0x07010103u, 0x05010103u,
    0x00FC0004u, 0x00FC0006u, 0x01FD0105u, 0xFFFD0105u, 0x00FCFE02u, 0x00FCFE04u, 0x01FDFF03u, 0xFFFDFF03u, 0xFEFCFE04u, 0xFEFCFE06u, 0xFFFDFF05u, 0xFDFDFF05u, 0x00FAFE04u, 0x00FAFE06u, 0x01FBFF05u, 0xFFFBFF05u,
    0x00FC0404u, 0x00FC0406u, 0x01FD0505u, 0xFFFD0505u, 0x00FC0202u, 0x00FC0204u, 0x01FD0303u, 0xFFFD0303u, 0xFEFC0204u, 0xFEFC0206u, 0xFFFD0305u, 0xFDFD0305u, 0x00FA0204u, 0x00FA0206u, 0x01FB0305u, 0xFFFB0305u,
    0x02FA0202u, 0x02FA0204u, 0x03FB0303u, 0x01FB0303u, 0x02FA0000u, 0x02FA0002u, 0x03FB0101u, 0x01FB0101u, 0x00FA0002u, 0x00FA0004u, 0x01FB0103u, 0xFFFB0103u, 0x02F80002u, 0x02F80004u, 0x03F90103u, 0x01F90103u,
    0x02FE0202u, 0x02FE0204u, 0x03FF0303u, 0x01FF0303u, 0x02FE0000u, 0x02FE0002u, 0x03FF0101u, 0x01FF0101u, 0x00FE0002u, 0x00FE0004u, 0x01FF0103u, 0xFFFF0103u, 0x02FC0002u, 0x02FC0004u, 0x03FD0103u, 0x01FD0103u,
    0x0004FC00u, 0x0004FC02u, 0x0105FD01u, 0xFF05FD01u, 0x0004FAFEu, 0x0004FA00u, 0x0105FBFFu, 0xFF05FBFFu, 0xFE04FA00u, 0xFE04FA02u, 0xFF05FB01u, 0xFD05FB01u, 0x0002FA00u, 0x0002FA02u, 0x0103FB01u, 0xFF03FB01u,
    0x00040000u, 0x00040002u, 0x01050101u, 0xFF050101u, 0x0004FEFEu, 0x0004FE00u, 0x0105FFFFu, 0xFF05FFFFu, 0xFE04FE00u, 0xFE04FE02u, 0xFF05FF01u, 0xFD05FF01u, 0x0002FE00u, 0x0002FE02u, 0x0103FF01u, 0xFF03FF01u,
    0x0202FEFEu, 0x0202FE00u, 0x0303FFFFu, 0x0103FFFFu, 0x0202FCFCu, 0x0202FCFEu, 0x0303FDFDu, 0x0103FDFDu, 0x0002FCFEu, 0x0002FC00u, 0x0103FDFFu, 0xFF03FDFFu, 0x0200FCFEu, 0x0200FC00u, 0x0301FDFFu, 0x0101FDFFu,
    0x0206FEFEu, 0x0206FE00u, 0x0307FFFFu, 0x0107FFFFu, 0x0206FCFCu, 0x0206FCFEu, 0x0307FDFDu, 0x0107FDFDu, 0x0006FCFEu, 0x0006FC00u, 0x0107FDFFu, 0xFF07FDFFu, 0x0204FCFEu, 0x0204FC00u, 0x0305FDFFu, 0x0105FDFFu,
    0xFC00FC00u, 0xFC00FC02u, 0xFD01FD01u, 0xFB01FD01u, 0xFC00FAFEu, 0xFC00FA00u, 0xFD01FBFFu, 0xFB01FBFFu, 0xFA00FA00u, 0xFA00FA02u, 0xFB01FB01u, 0xF901FB01u, 0xFCFEFA00u, 0xFCFEFA02u, 0xFDFFFB01u, 0xFBFFFB01u,
    0xFC000000u, 0xFC000002u, 0xFD010101u, 0xFB010101u, 0xFC00FEFEu, 0xFC00FE00u, 0xFD01FFFFu, 0xFB01FFFFu, 0xFA00FE00u, 0xFA00FE02u, 0xFB01FF01u, 0xF901FF01u, 0xFCFEFE00u, 0xFCFEFE02u, 0xFDFFFF01u, 0xFBFFFF01u,
    0xFEFEFEFEu, 0xFEFEFE00u, 0xFFFFFFFFu, 0xFDFFFFFFu, 0xFEFEFCFCu, 0xFEFEFCFEu, 0xFFFFFDFDu, 0xFDFFFDFDu, 0xFCFEFCFEu, 0xFCFEFC00u, 0xFDFFFDFFu, 0xFBFFFDFFu, 0xFEFCFCFEu, 0xFEFCFC00u, 0xFFFDFDFFu, 0xFDFDFDFFu,
    0xFE02FEFEu, 0xFE02FE00u, 0xFF03FFFFu, 0xFD03FFFFu, 0xFE02FCFCu, 0xFE02FCFEu, 0xFF03FDFDu, 0xFD03FDFDu, 0xFC02FCFEu, 0xFC02FC00u, 0xFD03FDFFu, 0xFB03FDFFu, 0xFE00FCFEu, 0xFE00FC00u, 0xFF01FDFFu, 0xFD01FDFFu,
    0x0400FC00u, 0x0400FC02u, 0x0501FD01u, 0x0301FD01u, 0x0400FAFEu, 0x0400FA00u, 0x0501FBFFu, 0x0301FBFFu, 0x0200FA00u, 0x0200FA02u, 0x0301FB01u, 0x0101FB01u, 0x04FEFA00u, 0x04FEFA02u, 0x05FFFB01u, 0x03FFFB01u,
    0x04000000u, 0x04000002u, 0x05010101u, 0x03010101u, 0x0400FEFEu, 0x0400FE00u, 0x0501FFFFu, 0x0301FFFFu, 0x0200FE00u, 0x0200FE02u, 0x0301FF01u, 0x0101FF01u, 0x04FEFE00u, 0x04FEFE02u, 0x05FFFF01u, 0x03FFFF01u,
    0x06FEFEFEu, 0x06FEFE00u, 0x07FFFFFFu, 0x05FFFFFFu, 0x06FEFCFCu, 0x06FEFCFEu, 0x07FFFDFDu, 0x05FFFDFDu, 0x04FEFCFEu, 0x04FEFC00u, 0x05FFFDFFu, 0x03FFFDFFu, 0x06FCFCFEu, 0x06FCFC00u, 0x07FDFDFFu, 0x05FDFDFFu,
    0x0602FEFEu, 0x0602FE00u, 0x0703FFFFu, 0x0503FFFFu, 0x0602FCFCu, 0x0602FCFEu, 0x0703FDFDu, 0x0503FDFDu, 0x0402FCFEu, 0x0402FC00u, 0x0503FDFFu, 0x0303FDFFu, 0x0600FCFEu, 0x0600FC00u, 0x0701FDFFu, 0x0501FDFFu,
    0x00FCFC00u, 0x00FCFC02u, 0x01FDFD01u, 0xFFFDFD01u, 0x00FCFAFEu, 0x00FCFA00u, 0x01FDFBFFu, 0xFFFDFBFFu, 0xFEFCFA00u, 0xFEFCFA02u, 0xFFFDFB01u, 0xFDFDFB01u, 0x00FAFA00u, 0x00FAFA02u, 0x01FBFB01u, 0xFFFBFB01u,
    0x00FC0000u, 0x00FC0002u, 0x01FD0101u, 0xFFFD0101u, 0x00FCFEFEu, 0x00FCFE00u, 0x01FDFFFFu, 0xFFFDFFFFu, 0xFEFCFE00u, 0xFEFCFE02u, 0xFFFDFF01u, 0xFDFDFF01u, 0x00FAFE00u, 0x00FAFE02u, 0x01FBFF01u, 0xFFFBFF01u,
    0x02FAFEFEu, 0x02FAFE00u, 0x03FBFFFFu, 0x01FBFFFFu, 0x02FAFCFCu, 0x02FAFCFEu, 0x03FBFDFDu, 0x01FBFDFDu, 0x00FAFCFEu, 0x00FAFC00u, 0x01FBFDFFu, 0xFFFBFDFFu, 0x02F8FCFEu, 0x02F8FC00u, 0x03F9FDFFu, 0x01F9FDFFu,
    0x02FEFEFEu, 0x02FEFE00u, 0x03FFFFFFu, 0x01FFFFFFu, 0x02FEFCFCu, 0x02FEFCFEu, 0x03FFFDFDu, 0x01FFFDFDu, 0x00FEFCFEu, 0x00FEFC00u, 0x01FFFDFFu, 0xFFFFFDFFu, 0x02FCFCFEu, 0x02FCFC00u, 0x03FDFDFFu, 0x01FDFDFFu,
    0x000004FCu, 0x000004FEu, 0x010105FDu, 0xFF0105FDu, 0x000002FAu, 0x000002FCu, 0x010103FBu, 0xFF0103FBu, 0xFE0002FCu, 0xFE0002FEu, 0xFF0103FDu, 0xFD0103FDu, 0x00FE02FCu, 0x00FE02FEu, 0x01FF03FDu, 0xFFFF03FDu,
    0x000008FCu, 0x000008FEu, 0x010109FDu, 0xFF0109FDu, 0x000006FAu, 0x000006FCu, 0x010107FBu, 0xFF0107FBu, 0xFE0006FCu, 0xFE0006FEu, 0xFF0107FDu, 0xFD0107FDu, 0x00FE06FCu, 0x00FE06FEu, 0x01FF07FDu, 0xFFFF07FDu,
    0x02FE06FAu, 0x02FE06FCu, 0x03FF07FBu, 0x01FF07FBu, 0x02FE04F8u, 0x02FE04FAu, 0x03FF05F9u, 0x01FF05F9u, 0x00FE04FAu, 0x00FE04FCu, 0x01FF05FBu, 0xFFFF05FBu, 0x02FC04FAu, 0x02FC04FCu, 0x03FD05FBu, 0x01FD05FBu,
    0x020206FAu, 0x020206FCu, 0x030307FBu, 0x010307FBu, 0x020204F8u, 0x020204FAu, 0x030305F9u, 0x010305F9u, 0x000204FAu, 0x000204FCu, 0x010305FBu, 0xFF0305FBu, 0x020004FAu, 0x020004FCu, 0x030105FBu, 0x010105FBu,
    0x0000FCFCu, 0x0000FCFEu, 0x0101FDFDu, 0xFF01FDFDu, 0x0000FAFAu, 0x0000FAFCu, 0x0101FBFBu, 0xFF01FBFBu, 0xFE00FAFCu, 0xFE00FAFEu, 0xFF01FBFDu, 0xFD01FBFDu, 0x00FEFAFCu, 0x00FEFAFEu, 0x01FFFBFDu, 0xFFFFFBFDu,
    0x000000FCu, 0x000000FEu, 0x010101FDu, 0xFF0101FDu, 0x0000FEFAu, 0x0000FEFCu, 0x0101FFFBu, 0xFF01FFFBu, 0xFE00FEFCu, 0xFE00FEFEu, 0xFF01FFFDu, 0xFD01FFFDu, 0x00FEFEFCu, 0x00FEFEFEu, 0x01FFFFFDu, 0xFFFFFFFDu,
    0x02FEFEFAu, 0x02FEFEFCu, 0x03FFFFFBu, 0x01FFFFFBu, 0x02FEFCF8u, 0x02FEFCFAu, 0x03FFFDF9u, 0x01FFFDF9u, 0x00FEFCFAu, 0x00FEFCFCu, 0x01FFFDFBu, 0xFFFFFDFBu, 0x02FCFCFAu, 0x02FCFCFCu, 0x03FDFDFBu, 0x01FDFDFBu,
    0x0202FEFAu, 0x0202FEFCu, 0x0303FFFBu, 0x0103FFFBu, 0x0202FCF8u, 0x0202FCFAu, 0x0303FDF9u, 0x0103FDF9u, 0x0002FCFAu, 0x0002FCFCu, 0x0103FDFBu, 0xFF03FDFBu, 0x0200FCFAu, 0x0200FCFCu, 0x0301FDFBu, 0x0101FDFBu,
    0x04FC0000u, 0x04FC0002u, 0x05FD0101u, 0x03FD0101u, 0x04FCFEFEu, 0x04FCFE00u, 0x05FDFFFFu, 0x03FDFFFFu, 0x02FCFE00u, 0x02FCFE02u, 0x03FDFF01u, 0x01FDFF01u, 0x04FAFE00u, 0x04FAFE02u, 0x05FBFF01u, 0x03FBFF01u,
    0x04FC0400u, 0x04FC0402u, 0x05FD0501u, 0x03FD0501u, 0x04FC02FEu, 0x04FC0200u, 0x05FD03FFu, 0x03FD03FFu, 0x02FC0200u, 0x02FC0202u, 0x03FD0301u, 0x01FD0301u, 0x04FA0200u, 0x04FA0202u, 0x05FB0301u, 0x03FB0301u,
    0x06FA02FEu, 0x06FA0200u, 0x07FB03FFu, 0x05FB03FFu, 0x06FA00FCu, 0x06FA00FEu, 0x07FB01FDu, 0x05FB01FDu, 0x04FA00FEu, 0x04FA0000u, 0x05FB01FFu, 0x03FB01FFu, 0x06F800FEu, 0x06F80000u, 0x07F901FFu, 0x05F901FFu,
    0x06FE02FEu, 0x06FE0200u, 0x07FF03FFu, 0x05FF03FFu, 0x06FE00FCu, 0x06FE00FEu, 0x07FF01FDu, 0x05FF01FDu, 0x04FE00FEu, 0x04FE0000u, 0x05FF01FFu, 0x03FF01FFu, 0x06FC00FEu, 0x06FC0000u, 0x07FD01FFu, 0x05FD01FFu,
    0xFCFC0000u, 0xFCFC0002u, 0xFDFD0101u, 0xFBFD0101u, 0xFCFCFEFEu, 0xFCFCFE00u, 0xFDFDFFFFu, 0xFBFDFFFFu, 0xFAFCFE00u, 0xFAFCFE02u, 0xFBFDFF01u, 0xF9FDFF01u, 0xFCFAFE00u, 0xFCFAFE02u, 0xFDFBFF01u, 0xFBFBFF01u,
    0xFCFC0400u, 0xFCFC0402u, 0xFDFD0501u, 0xFBFD0501u, 0xFCFC02FEu, 0xFCFC0200u, 0xFDFD03FFu, 0xFBFD03FFu, 0xFAFC0200u, 0xFAFC0202u, 0xFBFD0301u, 0xF9FD0301u, 0xFCFA0200u, 0xFCFA0202u, 0xFDFB0301u, 0xFBFB0301u,
    0xFEFA02FEu, 0xFEFA0200u, 0xFFFB03FFu, 0xFDFB03FFu, 0xFEFA00FCu, 0xFEFA00FEu, 0xFFFB01FDu, 0xFDFB01FDu, 0xFCFA00FEu, 0xFCFA0000u, 0xFDFB01FFu, 0xFBFB01FFu, 0xFEF800FEu, 0xFEF80000u, 0xFFF901FFu, 0xFDF901FFu,
    0xFEFE02FEu, 0xFEFE0200u, 0xFFFF03FFu, 0xFDFF03FFu, 0xFEFE00FCu, 0xFEFE00FEu, 0xFFFF01FDu, 0xFDFF01FDu, 0xFCFE00FEu, 0xFCFE0000u, 0xFDFF01FFu, 0xFBFF01FFu, 0xFEFC00FEu, 0xFEFC0000u, 0xFFFD01FFu, 0xFDFD01FFu,
    0x00FC00FCu, 0x00FC00FEu, 0x01FD01FDu, 0xFFFD01FDu, 0x00FCFEFAu, 0x00FCFEFCu, 0x01FDFFFBu, 0xFFFDFFFBu, 0xFEFCFEFCu, 0xFEFCFEFEu, 0xFFFDFFFDu, 0xFDFDFFFDu, 0x00FAFEFCu, 0x00FAFEFEu, 0x01FBFFFDu, 0xFFFBFFFDu,
    0x00FC04FCu, 0x00FC04FEu, 0x01FD05FDu, 0xFFFD05FDu, 0x00FC02FAu, 0x00FC02FCu, 0x01FD03FBu, 0xFFFD03FBu, 0xFEFC02FCu, 0xFEFC02FEu, 0xFFFD03FDu, 0xFDFD03FDu, 0x00FA02FCu, 0x00FA02FEu, 0x01FB03FDu, 0xFFFB03FDu,
    0x02FA02FAu, 0x02FA02FCu, 0x03FB03FBu, 0x01FB03FBu, 0x02FA00F8u, 0x02FA00FAu, 0x03FB01F9u, 0x01FB01F9u, 0x00FA00FAu, 0x00FA00FCu, 0x01FB01FBu, 0xFFFB01FBu, 0x02F800FAu, 0x02F800FCu, 0x03F901FBu, 0x01F901FBu,
    0x02FE02FAu, 0x02FE02FCu, 0x03FF03FBu, 0x01FF03FBu, 0x02FE00F8u, 0x02FE00FAu, 0x03FF01F9u, 0x01FF01F9u, 0x00FE00FAu, 0x00FE00FCu, 0x01FF01FBu, 0xFFFF01FBu, 0x02FC00FAu, 0x02FC00FCu, 0x03FD01FBu, 0x01FD01FBu,
    0x040000FCu, 0x040000FEu, 0x050101FDu, 0x030101FDu, 0x0400FEFAu, 0x0400FEFCu, 0x0501FFFBu, 0x0301FFFBu, 0x0200FEFCu, 0x0200FEFEu, 0x0301FFFDu, 0x0101FFFDu, 0x04FEFEFCu, 0x04FEFEFEu, 0x05FFFFFDu, 0x03FFFFFDu,
    0x040004FCu, 0x040004FEu, 0x050105FDu, 0x030105FDu, 0x040002FAu, 0x040002FCu, 0x050103FBu, 0x030103FBu, 0x020002FCu, 0x020002FEu, 0x030103FDu, 0x010103FDu, 0x04FE02FCu, 0x04FE02FEu, 0x05FF03FDu, 0x03FF03FDu,
    0x06FE02FAu, 0x06FE02FCu, 0x07FF03FBu, 0x05FF03FBu, 0x06FE00F8u, 0x06FE00FAu, 0x07FF01F9u, 0x05FF01F9u, 0x04FE00FAu, 0x04FE00FCu, 0x05FF01FBu, 0x03FF01FBu, 0x06FC00FAu, 0x06FC00FCu, 0x07FD01FBu, 0x05FD01FBu,
    0x060202FAu, 0x060202FCu, 0x070303FBu, 0x050303FBu, 0x060200F8u, 0x060200FAu, 0x070301F9u, 0x050301F9u, 0x040200FAu, 0x040200FCu, 0x050301FBu, 0x030301FBu, 0x060000FAu, 0x060000FCu, 0x070101FBu, 0x050101FBu,
    0xFC0000FCu, 0xFC0000FEu, 0xFD0101FDu, 0xFB0101FDu, 0xFC00FEFAu, 0xFC00FEFCu, 0xFD01FFFBu, 0xFB01FFFBu, 0xFA00FEFCu, 0xFA00FEFEu, 0xFB01FFFDu, 0xF901FFFDu, 0xFCFEFEFCu, 0xFCFEFEFEu, 0xFDFFFFFDu, 0xFBFFFFFDu,
    0xFC0004FCu, 0xFC0004FEu, 0xFD0105FDu, 0xFB0105FDu, 0xFC0002FAu, 0xFC0002FCu, 0xFD0103FBu, 0xFB0103FBu, 0xFA0002FCu, 0xFA0002FEu, 0xFB0103FDu, 0xF90103FDu, 0xFCFE02FCu, 0xFCFE02FEu, 0xFDFF03FDu, 0xFBFF03FDu,
    0xFEFE02FAu, 0xFEFE02FCu, 0xFFFF03FBu, 0xFDFF03FBu, 0xFEFE00F8u, 0xFEFE00FAu, 0xFFFF01F9u, 0xFDFF01F9u, 0xFCFE00FAu, 0xFCFE00FCu, 0xFDFF01FBu, 0xFBFF01FBu, 0xFEFC00FAu, 0xFEFC00FCu, 0xFFFD01FBu, 0xFDFD01FBu,
    0xFE0202FAu, 0xFE0202FCu, 0xFF0303FBu, 0xFD0303FBu, 0xFE0200F8u, 0xFE0200FAu, 0xFF0301F9u, 0xFD0301F9u, 0xFC0200FAu, 0xFC0200FCu, 0xFD0301FBu, 0xFB0301FBu, 0xFE0000FAu, 0xFE0000FCu, 0xFF0101FBu, 0xFD0101FBu,
    0x000400FCu, 0x000400FEu, 0x010501FDu, 0xFF0501FDu, 0x0004FEFAu, 0x0004FEFCu, 0x0105FFFBu, 0xFF05FFFBu, 0xFE04FEFCu, 0xFE04FEFEu, 0xFF05FFFDu, 0xFD05FFFDu, 0x0002FEFCu, 0x0002FEFEu, 0x0103FFFDu, 0xFF03FFFDu,
    0x000404FCu, 0x000404FEu, 0x010505FDu, 0xFF0505FDu, 0x000402FAu, 0x000402FCu, 0x010503FBu, 0xFF0503FBu, 0xFE0402FCu, 0xFE0402FEu, 0xFF0503FDu, 0xFD0503FDu, 0x000202FCu, 0x000202FEu, 0x010303FDu, 0xFF0303FDu,
    0x020202FAu, 0x020202FCu, 0x030303FBu, 0x010303FBu, 0x020200F8u, 0x020200FAu, 0x030301F9u, 0x010301F9u, 0x000200FAu, 0x000200FCu, 0x010301FBu, 0xFF0301FBu, 0x020000FAu, 0x020000FCu, 0x030101FBu, 0x010101FBu,
    0x020602FAu, 0x020602FCu, 0x030703FBu, 0x010703FBu, 0x020600F8u, 0x020600FAu, 0x030701F9u, 0x010701F9u, 0x000600FAu, 0x000600FCu, 0x010701FBu, 0xFF0701FBu, 0x020400FAu, 0x020400FCu, 0x030501FBu, 0x010501FBu,
    0x00FC0400u, 0x00FC0402u, 0x01FD0501u, 0xFFFD0501u, 0x00FC02FEu, 0x00FC0200u, 0x01FD03FFu, 0xFFFD03FFu, 0xFEFC0200u, 0xFEFC0202u, 0xFFFD0301u, 0xFDFD0301u, 0x00FA0200u, 0x00FA0202u, 0x01FB0301u, 0xFFFB0301u,
    0x00FC0800u, 0x00FC0802u, 0x01FD0901u, 0xFFFD0901u, 0x00FC06FEu, 0x00FC0600u, 0x01FD07FFu, 0xFFFD07FFu, 0xFEFC0600u, 0xFEFC0602u, 0xFFFD0701u, 0xFDFD0701u, 0x00FA0600u, 0x00FA0602u, 0x01FB0701u, 0xFFFB0701u,
    0x02FA06FEu, 0x02FA0600u, 0x03FB07FFu, 0x01FB07FFu, 0x02FA04FCu, 0x02FA04FEu, 0x03FB05FDu, 0x01FB05FDu, 0x00FA04FEu, 0x00FA0400u, 0x01FB05FFu, 0xFFFB05FFu, 0x02F804FEu, 0x02F80400u, 0x03F905FFu, 0x01F905FFu,
    0x02FE06FEu, 0x02FE0600u, 0x03FF07FFu, 0x01FF07FFu, 0x02FE04FCu, 0x02FE04FEu, 0x03FF05FDu, 0x01FF05FDu, 0x00FE04FEu, 0x00FE0400u, 0x01FF05FFu, 0xFFFF05FFu, 0x02FC04FEu, 0x02FC0400u, 0x03FD05FFu, 0x01FD05FFu,
    0x04000400u, 0x04000402u, 0x05010501u, 0x03010501u, 0x040002FEu, 0x04000200u, 0x050103FFu, 0x030103FFu, 0x02000200u, 0x02000202u, 0x03010301u, 0x01010301u, 0x04FE0200u, 0x04FE0202u, 0x05FF0301u, 0x03FF0301u,
    0x04000800u, 0x04000802u, 0x05010901u, 0x03010901u, 0x040006FEu, 0x04000600u, 0x050107FFu, 0x030107FFu, 0x02000600u, 0x02000602u, 0x03010701u, 0x01010701u, 0x04FE0600u, 0x04FE0602u, 0x05FF0701u, 0x03FF0701u,
    0x06FE06FEu, 0x06FE0600u, 0x07FF07FFu, 0x05FF07FFu, 0x06FE04FCu, 0x06FE04FEu, 0x07FF05FDu, 0x05FF05FDu, 0x04FE04FEu, 0x04FE0400u, 0x05FF05FFu, 0x03FF05FFu, 0x06FC04FEu, 0x06FC0400u, 0x07FD05FFu, 0x05FD05FFu,
    0x060206FEu, 0x06020600u, 0x070307FFu, 0x050307FFu, 0x060204FCu, 0x060204FEu, 0x070305FDu, 0x050305FDu, 0x040204FEu, 0x04020400u, 0x050305FFu, 0x030305FFu, 0x060004FEu, 0x06000400u, 0x070105FFu, 0x050105FFu,
    0xFC000400u, 0xFC000402u, 0xFD010501u, 0xFB010501u, 0xFC0002FEu, 0xFC000200u, 0xFD0103FFu, 0xFB0103FFu, 0xFA000200u, 0xFA000202u, 0xFB010301u, 0xF9010301u, 0xFCFE0200u, 0xFCFE0202u, 0xFDFF0301u, 0xFBFF0301u,
    0xFC000800u, 0xFC000802u, 0xFD010901u, 0xFB010901u, 0xFC0006FEu, 0xFC000600u, 0xFD0107FFu, 0xFB0107FFu, 0xFA000600u, 0xFA000602u, 0xFB010701u, 0xF9010701u, 0xFCFE0600u, 0xFCFE0602u, 0xFDFF0701u, 0xFBFF0701u,
    0xFEFE06FEu, 0xFEFE0600u, 0xFFFF07FFu, 0xFDFF07FFu, 0xFEFE04FCu, 0xFEFE04FEu, 0xFFFF05FDu, 0xFDFF05FDu, 0xFCFE04FEu, 0xFCFE0400u, 0xFDFF05FFu, 0xFBFF05FFu, 0xFEFC04FEu, 0xFEFC0400u, 0xFFFD05FFu, 0xFDFD05FFu,
    0xFE0206FEu, 0xFE020600u, 0xFF0307FFu, 0xFD0307FFu, 0xFE0204FCu, 0xFE0204FEu, 0xFF0305FDu, 0xFD0305FDu, 0xFC0204FEu, 0xFC020400u, 0xFD0305FFu, 0xFB0305FFu, 0xFE0004FEu, 0xFE000400u, 0xFF0105FFu, 0xFD0105FFu,
    0x00040400u, 0x00040402u, 0x01050501u, 0xFF050501u, 0x000402FEu, 0x00040200u, 0x010503FFu, 0xFF0503FFu, 0xFE040200u, 0xFE040202u, 0xFF050301u, 0xFD050301u, 0x00020200u, 0x00020202u, 0x01030301u, 0xFF030301u,
    0x00040800u, 0x00040802u, 0x01050901u, 0xFF050901u, 0x000406FEu, 0x00040600u, 0x010507FFu, 0xFF0507FFu, 0xFE040600u, 0xFE040602u, 0xFF050701u, 0xFD050701u, 0x00020600u, 0x00020602u, 0x01030701u, 0xFF030701u,
    0x020206FEu, 0x02020600u, 0x030307FFu, 0x010307FFu, 0x020204FCu, 0x020204FEu, 0x030305FDu, 0x010305FDu, 0x000204FEu, 0x00020400u, 0x010305FFu, 0xFF0305FFu, 0x020004FEu, 0x02000400u, 0x030105FFu, 0x010105FFu,
    0x020606FEu, 0x02060600u, 0x030707FFu, 0x010707FFu, 0x020604FCu, 0x020604FEu, 0x030705FDu, 0x010705FDu, 0x000604FEu, 0x00060400u, 0x010705FFu, 0xFF0705FFu, 0x020404FEu, 0x02040400u, 0x030505FFu, 0x010505FFu,
    0x000000F8u, 0x0000FEF6u, 0xFE00FEF8u, 0x00FEFEF8u, 0x000004F8u, 0x000002F6u, 0xFE0002F8u, 0x00FE02F8u, 0x02FE02F6u, 0x02FE00F4u, 0x00FE00F6u, 0x02FC00F6u, 0x020202F6u, 0x020200F4u, 0x000200F6u, 0x020000F6u,
    0x0000FCFCu, 0x0000FAFAu, 0xFE00FAFCu, 0x00FEFAFCu, 0x000000FCu, 0x0000FEFAu, 0xFE00FEFCu, 0x00FEFEFCu, 0x02FEFEFAu, 0x02FEFCF8u, 0x00FEFCFAu, 0x02FCFCFAu, 0x0202FEFAu, 0x0202FCF8u, 0x0002FCFAu, 0x0200FCFAu,
    0x000400FCu, 0x0004FEFAu, 0xFE04FEFCu, 0x0002FEFCu, 0x000404FCu, 0x000402FAu, 0xFE0402FCu, 0x000202FCu, 0x020202FAu, 0x020200F8u, 0x000200FAu, 0x020000FAu, 0x020602FAu, 0x020600F8u, 0x000600FAu, 0x020400FAu,
    0xFC0000FCu, 0xFC00FEFAu, 0xFA00FEFCu, 0xFCFEFEFCu, 0xFC0004FCu, 0xFC0002FAu, 0xFA0002FCu, 0xFCFE02FCu, 0xFEFE02FAu, 0xFEFE00F8u, 0xFCFE00FAu, 0xFEFC00FAu, 0xFE0202FAu, 0xFE0200F8u, 0xFC0200FAu, 0xFE0000FAu,
    0x0000F800u, 0x0000F6FEu, 0xFE00F600u, 0x00FEF600u, 0x0000FC00u, 0x0000FAFEu, 0xFE00FA00u, 0x00FEFA00u, 0x02FEFAFEu, 0x02FEF8FCu, 0x00FEF8FEu, 0x02FCF8FEu, 0x0202FAFEu, 0x0202F8FCu, 0x0002F8FEu, 0x0200F8FEu,
    0x0000F404u, 0x0000F202u, 0xFE00F204u, 0x00FEF204u, 0x0000F804u, 0x0000F602u, 0xFE00F604u, 0x00FEF604u, 0x02FEF602u, 0x02FEF400u, 0x00FEF402u, 0x02FCF402u, 0x0202F602u, 0x0202F400u, 0x0002F402u, 0x0200F402u,
    0x0004F804u, 0x0004F602u, 0xFE04F604u, 0x0002F604u, 0x0004FC04u, 0x0004FA02u, 0xFE04FA04u, 0x0002FA04u, 0x0202FA02u, 0x0202F800u, 0x0002F802u, 0x0200F802u, 0x0206FA02u, 0x0206F800u, 0x0006F802u, 0x0204F802u,
    0xFC00F804u, 0xFC00F602u, 0xFA00F604u, 0xFCFEF604u, 0xFC00FC04u, 0xFC00FA02u, 0xFA00FA04u, 0xFCFEFA04u, 0xFEFEFA02u, 0xFEFEF800u, 0xFCFEF802u, 0xFEFCF802u, 0xFE02FA02u, 0xFE02F800u, 0xFC02F802u, 0xFE00F802u,
    0x00F80000u, 0x00F8FEFEu, 0xFEF8FE00u, 0x00F6FE00u, 0x00F80400u, 0x00F802FEu, 0xFEF80200u, 0x00F60200u, 0x02F602FEu, 0x02F600FCu, 0x00F600FEu, 0x02F400FEu, 0x02FA02FEu, 0x02FA00FCu, 0x00FA00FEu, 0x02F800FEu,
    0x00F8FC04u, 0x00F8FA02u, 0xFEF8FA04u, 0x00F6FA04u, 0x00F80004u, 0x00F8FE02u, 0xFEF8FE04u, 0x00F6FE04u, 0x02F6FE02u, 0x02F6FC00u, 0x00F6FC02u, 0x02F4FC02u, 0x02FAFE02u, 0x02FAFC00u, 0x00FAFC02u, 0x02F8FC02u,
    0x00FC0004u, 0x00FCFE02u, 0xFEFCFE04u, 0x00FAFE04u, 0x00FC0404u, 0x00FC0202u, 0xFEFC0204u, 0x00FA0204u, 0x02FA0202u, 0x02FA0000u, 0x00FA0002u, 0x02F80002u, 0x02FE0202u, 0x02FE0000u, 0x00FE0002u, 0x02FC0002u,
    0xFCF80004u, 0xFCF8FE02u, 0xFAF8FE04u, 0xFCF6FE04u, 0xFCF80404u, 0xFCF80202u, 0xFAF80204u, 0xFCF60204u, 0xFEF60202u, 0xFEF60000u, 0xFCF60002u, 0xFEF40002u, 0xFEFA0202u, 0xFEFA0000u, 0xFCFA0002u, 0xFEF80002u,
    0xF8000000u, 0xF800FEFEu, 0xF600FE00u, 0xF8FEFE00u, 0xF8000400u, 0xF80002FEu, 0xF6000200u, 0xF8FE0200u, 0xFAFE02FEu, 0xFAFE00FCu, 0xF8FE00FEu, 0xFAFC00FEu, 0xFA0202FEu, 0xFA0200FCu, 0xF80200FEu, 0xFA0000FEu,
    0xF800FC04u, 0xF800FA02u, 0xF600FA04u, 0xF8FEFA04u, 0xF8000004u, 0xF800FE02u, 0xF600FE04u, 0xF8FEFE04u, 0xFAFEFE02u, 0xFAFEFC00u, 0xF8FEFC02u, 0xFAFCFC02u, 0xFA02FE02u, 0xFA02FC00u, 0xF802FC02u, 0xFA00FC02u,
    0xF8040004u, 0xF804FE02u, 0xF604FE04u, 0xF802FE04u, 0xF8040404u, 0xF8040202u, 0xF6040204u, 0xF8020204u, 0xFA020202u, 0xFA020000u, 0xF8020002u, 0xFA000002u, 0xFA060202u, 0xFA060000u, 0xF8060002u, 0xFA040002u,
    0xF4000004u, 0xF400FE02u, 0xF200FE04u, 0xF4FEFE04u, 0xF4000404u, 0xF4000202u, 0xF2000204u, 0xF4FE0204u, 0xF6FE0202u, 0xF6FE0000u, 0xF4FE0002u, 0xF6FC0002u, 0xF6020202u, 0xF6020000u, 0xF4020002u, 0xF6000002u,
    0xFCFCFCFCu, 0xFCFCFAFAu, 0xFAFCFAFCu, 0xFCFAFAFCu, 0xFCFC00FCu, 0xFCFCFEFAu, 0xFAFCFEFCu, 0xFCFAFEFCu, 0xFEFAFEFAu, 0xFEFAFCF8u, 0xFCFAFCFAu, 0xFEF8FCFAu, 0xFEFEFEFAu, 0xFEFEFCF8u, 0xFCFEFCFAu, 0xFEFCFCFAu,
    0xFCFCF800u, 0xFCFCF6FEu, 0xFAFCF600u, 0xFCFAF600u, 0xFCFCFC00u, 0xFCFCFAFEu, 0xFAFCFA00u, 0xFCFAFA00u, 0xFEFAFAFEu, 0xFEFAF8FCu, 0xFCFAF8FEu, 0xFEF8F8FEu, 0xFEFEFAFEu, 0xFEFEF8FCu, 0xFCFEF8FEu, 0xFEFCF8FEu,
    0xFC00FC00u, 0xFC00FAFEu, 0xFA00FA00u, 0xFCFEFA00u, 0xFC000000u, 0xFC00FEFEu, 0xFA00FE00u, 0xFCFEFE00u, 0xFEFEFEFEu, 0xFEFEFCFCu, 0xFCFEFCFEu, 0xFEFCFCFEu, 0xFE02FEFEu, 0xFE02FCFCu, 0xFC02FCFEu, 0xFE00FCFEu,
    0xF8FCFC00u, 0xF8FCFAFEu, 0xF6FCFA00u, 0xF8FAFA00u, 0xF8FC0000u, 0xF8FCFEFEu, 0xF6FCFE00u, 0xF8FAFE00u, 0xFAFAFEFEu, 0xFAFAFCFCu, 0xF8FAFCFEu, 0xFAF8FCFEu, 0xFAFEFEFEu, 0xFAFEFCFCu, 0xF8FEFCFEu, 0xFAFCFCFEu,
    0x04FCFCFCu, 0x04FCFAFAu, 0x02FCFAFCu, 0x04FAFAFCu, 0x04FC00FCu, 0x04FCFEFAu, 0x02FCFEFCu, 0x04FAFEFCu, 0x06FAFEFAu, 0x06FAFCF8u, 0x04FAFCFAu, 0x06F8FCFAu, 0x06FEFEFAu, 0x06FEFCF8u, 0x04FEFCFAu, 0x06FCFCFAu,
    0x04FCF800u, 0x04FCF6FEu, 0x02FCF600u, 0x04FAF600u, 0x04FCFC00u, 0x04FCFAFEu, 0x02FCFA00u, 0x04FAFA00u, 0x06FAFAFEu, 0x06FAF8FCu, 0x04FAF8FEu, 0x06F8F8FEu, 0x06FEFAFEu, 0x06FEF8FCu, 0x04FEF8FEu, 0x06FCF8FEu,
    0x0400FC00u, 0x0400FAFEu, 0x0200FA00u, 0x04FEFA00u, 0x04000000u, 0x0400FEFEu, 0x0200FE00u, 0x04FEFE00u, 0x06FEFEFEu, 0x06FEFCFCu, 0x04FEFCFEu, 0x06FCFCFEu, 0x0602FEFEu, 0x0602FCFCu, 0x0402FCFEu, 0x0600FCFEu,
    0x00FCFC00u, 0x00FCFAFEu, 0xFEFCFA00u, 0x00FAFA00u, 0x00FC0000u, 0x00FCFEFEu, 0xFEFCFE00u, 0x00FAFE00u, 0x02FAFEFEu, 0x02FAFCFCu, 0x00FAFCFEu, 0x02F8FCFEu, 0x02FEFEFEu, 0x02FEFCFCu, 0x00FEFCFEu, 0x02FCFCFEu,
    0xFC04FCFCu, 0xFC04FAFAu, 0xFA04FAFCu, 0xFC02FAFCu, 0xFC0400FCu, 0xFC04FEFAu, 0xFA04FEFCu, 0xFC02FEFCu, 0xFE02FEFAu, 0xFE02FCF8u, 0xFC02FCFAu, 0xFE00FCFAu, 0xFE06FEFAu, 0xFE06FCF8u, 0xFC06FCFAu, 0xFE04FCFAu,
    0xFC04F800u, 0xFC04F6FEu, 0xFA04F600u, 0xFC02F600u, 0xFC04FC00u, 0xFC04FAFEu, 0xFA04FA00u, 0xFC02FA00u, 0xFE02FAFEu, 0xFE02F8FCu, 0xFC02F8FEu, 0xFE00F8FEu, 0xFE06FAFEu, 0xFE06F8FCu, 0xFC06F8FEu, 0xFE04F8FEu,
    0xFC08FC00u, 0xFC08FAFEu, 0xFA08FA00u, 0xFC06FA00u, 0xFC080000u, 0xFC08FEFEu, 0xFA08FE00u, 0xFC06FE00u, 0xFE06FEFEu, 0xFE06FCFCu, 0xFC06FCFEu, 0xFE04FCFEu, 0xFE0AFEFEu, 0xFE0AFCFCu, 0xFC0AFCFEu, 0xFE08FCFEu,
    0xF804FC00u, 0xF804FAFEu, 0xF604FA00u, 0xF802FA00u, 0xF8040000u, 0xF804FEFEu, 0xF604FE00u, 0xF802FE00u, 0xFA02FEFEu, 0xFA02FCFCu, 0xF802FCFEu, 0xFA00FCFEu, 0xFA06FEFEu, 0xFA06FCFCu, 0xF806FCFEu, 0xFA04FCFEu,
    0x0404FCFCu, 0x0404FAFAu, 0x0204FAFCu, 0x0402FAFCu, 0x040400FCu, 0x0404FEFAu, 0x0204FEFCu, 0x0402FEFCu, 0x0602FEFAu, 0x0602FCF8u, 0x0402FCFAu, 0x0600FCFAu, 0x0606FEFAu, 0x0606FCF8u, 0x0406FCFAu, 0x0604FCFAu,
    0x0404F800u, 0x0404F6FEu, 0x0204F600u, 0x0402F600u, 0x0404FC00u, 0x0404FAFEu, 0x0204FA00u, 0x0402FA00u, 0x0602FAFEu, 0x0602F8FCu, 0x0402F8FEu, 0x0600F8FEu, 0x0606FAFEu, 0x0606F8FCu, 0x0406F8FEu, 0x0604F8FEu,
    0x0408FC00u, 0x0408FAFEu, 0x0208FA00u, 0x0406FA00u, 0x04080000u, 0x0408FEFEu, 0x0208FE00u, 0x0406FE00u, 0x0606FEFEu, 0x0606FCFCu, 0x0406FCFEu, 0x0604FCFEu, 0x060AFEFEu, 0x060AFCFCu, 0x040AFCFEu, 0x0608FCFEu,
    0x0004FC00u, 0x0004FAFEu, 0xFE04FA00u, 0x0002FA00u, 0x00040000u, 0x0004FEFEu, 0xFE04FE00u, 0x0002FE00u, 0x0202FEFEu, 0x0202FCFCu, 0x0002FCFEu, 0x0200FCFEu, 0x0206FEFEu, 0x0206FCFCu, 0x0006FCFEu, 0x0204FCFEu,
    0xFCFC04FCu, 0xFCFC02FAu, 0xFAFC02FCu, 0xFCFA02FCu, 0xFCFC08FCu, 0xFCFC06FAu, 0xFAFC06FCu, 0xFCFA06FCu, 0xFEFA06FAu, 0xFEFA04F8u, 0xFCFA04FAu, 0xFEF804FAu, 0xFEFE06FAu, 0xFEFE04F8u, 0xFCFE04FAu, 0xFEFC04FAu,
    0xFCFC0000u, 0xFCFCFEFEu, 0xFAFCFE00u, 0xFCFAFE00u, 0xFCFC0400u, 0xFCFC02FEu, 0xFAFC0200u, 0xFCFA0200u, 0xFEFA02FEu, 0xFEFA00FCu, 0xFCFA00FEu, 0xFEF800FEu, 0xFEFE02FEu, 0xFEFE00FCu, 0xFCFE00FEu, 0xFEFC00FEu,
    0xFC000400u, 0xFC0002FEu, 0xFA000200u, 0xFCFE0200u, 0xFC000800u, 0xFC0006FEu, 0xFA000600u, 0xFCFE0600u, 0xFEFE06FEu, 0xFEFE04FCu, 0xFCFE04FEu, 0xFEFC04FEu, 0xFE0206FEu, 0xFE0204FCu, 0xFC0204FEu, 0xFE0004FEu,
    0xF8FC0400u, 0xF8FC02FEu, 0xF6FC0200u, 0xF8FA0200u, 0xF8FC0800u, 0xF8FC06FEu, 0xF6FC0600u, 0xF8FA0600u, 0xFAFA06FEu, 0xFAFA04FCu, 0xF8FA04FEu, 0xFAF804FEu, 0xFAFE06FEu, 0xFAFE04FCu, 0xF8FE04FEu, 0xFAFC04FEu,
    0x04FC04FCu, 0x04FC02FAu, 0x02FC02FCu, 0x04FA02FCu, 0x04FC08FCu, 0x04FC06FAu, 0x02FC06FCu, 0x04FA06FCu, 0x06FA06FAu, 0x06FA04F8u, 0x04FA04FAu, 0x06F804FAu, 0x06FE06FAu, 0x06FE04F8u, 0x04FE04FAu, 0x06FC04FAu,
    0x04FC0000u, 0x04FCFEFEu, 0x02FCFE00u, 0x04FAFE00u, 0x04FC0400u, 0x04FC02FEu, 0x02FC0200u, 0x04FA0200u, 0x06FA02FEu, 0x06FA00FCu, 0x04FA00FEu, 0x06F800FEu, 0x06FE02FEu, 0x06FE00FCu, 0x04FE00FEu, 0x06FC00FEu,
    0x04000400u, 0x040002FEu, 0x02000200u, 0x04FE0200u, 0x04000800u, 0x040006FEu, 0x02000600u, 0x04FE0600u, 0x06FE06FEu, 0x06FE04FCu, 0x04FE04FEu, 0x06FC04FEu, 0x060206FEu, 0x060204FCu, 0x040204FEu, 0x060004FEu,
    0x00FC0400u, 0x00FC02FEu, 0xFEFC0200u, 0x00FA0200u, 0x00FC0800u, 0x00FC06FEu, 0xFEFC0600u, 0x00FA0600u, 0x02FA06FEu, 0x02FA04FCu, 0x00FA04FEu, 0x02F804FEu, 0x02FE06FEu, 0x02FE04FCu, 0x00FE04FEu, 0x02FC04FEu,
    0xFC0404FCu, 0xFC0402FAu, 0xFA0402FCu, 0xFC0202FCu, 0xFC0408FCu, 0xFC0406FAu, 0xFA0406FCu, 0xFC0206FCu, 0xFE0206FAu, 0xFE0204F8u, 0xFC0204FAu, 0xFE0004FAu, 0xFE0606FAu, 0xFE0604F8u, 0xFC0604FAu, 0xFE0404FAu,
    0xFC040000u, 0xFC04FEFEu, 0xFA04FE00u, 0xFC02FE00u, 0xFC040400u, 0xFC0402FEu, 0xFA040200u, 0xFC020200u, 0xFE0202FEu, 0xFE0200FCu, 0xFC0200FEu, 0xFE0000FEu, 0xFE0602FEu, 0xFE0600FCu, 0xFC0600FEu, 0xFE0400FEu,
    0xFC080400u, 0xFC0802FEu, 0xFA080200u, 0xFC060200u, 0xFC080800u, 0xFC0806FEu, 0xFA080600u, 0xFC060600u, 0xFE0606FEu, 0xFE0604FCu, 0xFC0604FEu, 0xFE0404FEu, 0xFE0A06FEu, 0xFE0A04FCu, 0xFC0A04FEu, 0xFE0804FEu,
    0xF8040400u, 0xF80402FEu, 0xF6040200u, 0xF8020200u, 0xF8040800u, 0xF80406FEu, 0xF6040600u, 0xF8020600u, 0xFA0206FEu, 0xFA0204FCu, 0xF80204FEu, 0xFA0004FEu, 0xFA0606FEu, 0xFA0604FCu, 0xF80604FEu, 0xFA0404FEu,
    0x040404FCu, 0x040402FAu, 0x020402FCu, 0x040202FCu, 0x040408FCu, 0x040406FAu, 0x020406FCu, 0x040206FCu, 0x060206FAu, 0x060204F8u, 0x040204FAu, 0x060004FAu, 0x060606FAu, 0x060604F8u, 0x040604FAu, 0x060404FAu,
    0x04040000u, 0x0404FEFEu, 0x0204FE00u, 0x0402FE00u, 0x04040400u, 0x040402FEu, 0x02040200u, 0x04020200u, 0x060202FEu, 0x060200FCu, 0x040200FEu, 0x060000FEu, 0x060602FEu, 0x060600FCu, 0x040600FEu, 0x060400FEu,
    0x04080400u, 0x040802FEu, 0x02080200u, 0x04060200u, 0x04080800u, 0x040806FEu, 0x02080600u, 0x04060600u, 0x060606FEu, 0x060604FCu, 0x040604FEu, 0x060404FEu, 0x060A06FEu, 0x060A04FCu, 0x040A04FEu, 0x060804FEu,
    0x00040400u, 0x000402FEu, 0xFE040200u, 0x00020200u, 0x00040800u, 0x000406FEu, 0xFE040600u, 0x00020600u, 0x020206FEu, 0x020204FCu, 0x000204FEu, 0x020004FEu, 0x020606FEu, 0x020604FCu, 0x000604FEu, 0x020404FEu,
    0x00000008u, 0x0000FE06u, 0xFE00FE08u, 0x00FEFE08u, 0x00000408u, 0x00000206u, 0xFE000208u, 0x00FE0208u, 0x02FE0206u, 0x02FE0004u, 0x00FE0006u, 0x02FC0006u, 0x02020206u, 0x02020004u, 0x00020006u, 0x02000006u,
    0x0000FC0Cu, 0x0000FA0Au, 0xFE00FA0Cu, 0x00FEFA0Cu, 0x0000000Cu, 0x0000FE0Au, 0xFE00FE0Cu, 0x00FEFE0Cu, 0x02FEFE0Au, 0x02FEFC08u, 0x00FEFC0Au, 0x02FCFC0Au, 0x0202FE0Au, 0x0202FC08u, 0x0002FC0Au, 0x0200FC0Au,
    0x0004000Cu, 0x0004FE0Au, 0xFE04FE0Cu, 0x0002FE0Cu, 0x0004040Cu, 0x0004020Au, 0xFE04020Cu, 0x0002020Cu, 0x0202020Au, 0x02020008u, 0x0002000Au, 0x0200000Au, 0x0206020Au, 0x02060008u, 0x0006000Au, 0x0204000Au,
    0xFC00000Cu, 0xFC00FE0Au, 0xFA00FE0Cu, 0xFCFEFE0Cu, 0xFC00040Cu, 0xFC00020Au, 0xFA00020Cu, 0xFCFE020Cu, 0xFEFE020Au, 0xFEFE0008u, 0xFCFE000Au, 0xFEFC000Au, 0xFE02020Au, 0xFE020008u, 0xFC02000Au, 0xFE00000Au,
    0x00000800u, 0x000006FEu, 0xFE000600u, 0x00FE0600u, 0x00000C00u, 0x00000AFEu, 0xFE000A00u, 0x00FE0A00u, 0x02FE0AFEu, 0x02FE08FCu, 0x00FE08FEu, 0x02FC08FEu, 0x02020AFEu, 0x020208FCu, 0x000208FEu, 0x020008FEu,
    0x00000404u, 0x00000202u, 0xFE000204u, 0x00FE0204u, 0x00000804u, 0x00000602u, 0xFE000604u, 0x00FE0604u, 0x02FE0602u, 0x02FE0400u, 0x00FE0402u, 0x02FC0402u, 0x02020602u, 0x02020400u, 0x00020402u, 0x02000402u,
    0x00040804u, 0x00040602u, 0xFE040604u, 0x00020604u, 0x00040C04u, 0x00040A02u, 0xFE040A04u, 0x00020A04u, 0x02020A02u, 0x02020800u, 0x00020802u, 0x02000802u, 0x02060A02u, 0x02060800u, 0x00060802u, 0x02040802u,
    0xFC000804u, 0xFC000602u, 0xFA000604u, 0xFCFE0604u, 0xFC000C04u, 0xFC000A02u, 0xFA000A04u, 0xFCFE0A04u, 0xFEFE0A02u, 0xFEFE0800u, 0xFCFE0802u, 0xFEFC0802u, 0xFE020A02u, 0xFE020800u, 0xFC020802u, 0xFE000802u,
    0x00080000u, 0x0008FEFEu, 0xFE08FE00u, 0x0006FE00u, 0x00080400u, 0x000802FEu, 0xFE080200u, 0x00060200u, 0x020602FEu, 0x020600FCu, 0x000600FEu, 0x020400FEu, 0x020A02FEu, 0x020A00FCu, 0x000A00FEu, 0x020800FEu,
    0x0008FC04u, 0x0008FA02u, 0xFE08FA04u, 0x0006FA04u, 0x00080004u, 0x0008FE02u, 0xFE08FE04u, 0x0006FE04u, 0x0206FE02u, 0x0206FC00u, 0x0006FC02u, 0x0204FC02u, 0x020AFE02u, 0x020AFC00u, 0x000AFC02u, 0x0208FC02u,
    0x000C0004u, 0x000CFE02u, 0xFE0CFE04u, 0x000AFE04u, 0x000C0404u, 0x000C0202u, 0xFE0C0204u, 0x000A0204u, 0x020A0202u, 0x020A0000u, 0x000A0002u, 0x02080002u, 0x020E0202u, 0x020E0000u, 0x000E0002u, 0x020C0002u,
    0xFC080004u, 0xFC08FE02u, 0xFA08FE04u, 0xFC06FE04u, 0xFC080404u, 0xFC080202u, 0xFA080204u, 0xFC060204u, 0xFE060202u, 0xFE060000u, 0xFC060002u, 0xFE040002u, 0xFE0A0202u, 0xFE0A0000u, 0xFC0A0002u, 0xFE080002u,
    0x08000000u, 0x0800FEFEu, 0x0600FE00u, 0x08FEFE00u, 0x08000400u, 0x080002FEu, 0x06000200u, 0x08FE0200u, 0x0AFE02FEu, 0x0AFE00FCu, 0x08FE00FEu, 0x0AFC00FEu, 0x0A0202FEu, 0x0A0200FCu, 0x080200FEu, 0x0A0000FEu,
    0x0800FC04u, 0x0800FA02u, 0x0600FA04u, 0x08FEFA04u, 0x08000004u, 0x0800FE02u, 0x0600FE04u, 0x08FEFE04u, 0x0AFEFE02u, 0x0AFEFC00u, 0x08FEFC02u, 0x0AFCFC02u, 0x0A02FE02u, 0x0A02FC00u, 0x0802FC02u, 0x0A00FC02u,
    0x08040004u, 0x0804FE02u, 0x0604FE04u, 0x0802FE04u, 0x08040404u, 0x08040202u, 0x06040204u, 0x08020204u, 0x0A020202u, 0x0A020000u, 0x08020002u, 0x0A000002u, 0x0A060202u, 0x0A060000u, 0x08060002u, 0x0A040002u,
    0x04000004u, 0x0400FE02u, 0x0200FE04u, 0x04FEFE04u, 0x04000404u, 0x04000202u, 0x02000204u, 0x04FE0204u, 0x06FE0202u, 0x06FE0000u, 0x04FE0002u, 0x06FC0002u, 0x06020202u, 0x06020000u, 0x04020002u, 0x06000002u,
    0x04040404u, 0x04040202u, 0x02040204u, 0x04020204u, 0x04040804u, 0x04040602u, 0x02040604u, 0x04020604u, 0x06020602u, 0x06020400u, 0x04020402u, 0x06000402u, 0x06060602u, 0x06060400u, 0x04060402u, 0x06040402u,
    0x04040008u, 0x0404FE06u, 0x0204FE08u, 0x0402FE08u, 0x04040408u, 0x04040206u, 0x02040208u, 0x04020208u, 0x06020206u, 0x06020004u, 0x04020006u, 0x06000006u, 0x06060206u, 0x06060004u, 0x04060006u, 0x06040006u,
    0x04080408u, 0x04080206u, 0x02080208u, 0x04060208u, 0x04080808u, 0x04080606u, 0x02080608u, 0x04060608u, 0x06060606u, 0x06060404u, 0x04060406u, 0x06040406u, 0x060A0606u, 0x060A0404u, 0x040A0406u, 0x06080406u,
    0x00040408u, 0x00040206u, 0xFE040208u, 0x00020208u, 0x00040808u, 0x00040606u, 0xFE040608u, 0x00020608u, 0x02020606u, 0x02020404u, 0x00020406u, 0x02000406u, 0x02060606u, 0x02060404u, 0x00060406u, 0x02040406u,
    0xFC040404u, 0xFC040202u, 0xFA040204u, 0xFC020204u, 0xFC040804u, 0xFC040602u, 0xFA040604u, 0xFC020604u, 0xFE020602u, 0xFE020400u, 0xFC020402u, 0xFE000402u, 0xFE060602u, 0xFE060400u, 0xFC060402u, 0xFE040402u,
    0xFC040008u, 0xFC04FE06u, 0xFA04FE08u, 0xFC02FE08u, 0xFC040408u, 0xFC040206u, 0xFA040208u, 0xFC020208u, 0xFE020206u, 0xFE020004u, 0xFC020006u, 0xFE000006u, 0xFE060206u, 0xFE060004u, 0xFC060006u, 0xFE040006u,
    0xFC080408u, 0xFC080206u, 0xFA080208u, 0xFC060208u, 0xFC080808u, 0xFC080606u, 0xFA080608u, 0xFC060608u, 0xFE060606u, 0xFE060404u, 0xFC060406u, 0xFE040406u, 0xFE0A0606u, 0xFE0A0404u, 0xFC0A0406u, 0xFE080406u,
    0xF8040408u, 0xF8040206u, 0xF6040208u, 0xF8020208u, 0xF8040808u, 0xF8040606u, 0xF6040608u, 0xF8020608u, 0xFA020606u, 0xFA020404u, 0xF8020406u, 0xFA000406u, 0xFA060606u, 0xFA060404u, 0xF8060406u, 0xFA040406u,
    0x04FC0404u, 0x04FC0202u, 0x02FC0204u, 0x04FA0204u, 0x04FC0804u, 0x04FC0602u, 0x02FC0604u, 0x04FA0604u, 0x06FA0602u, 0x06FA0400u, 0x04FA0402u, 0x06F80402u, 0x06FE0602u, 0x06FE0400u, 0x04FE0402u, 0x06FC0402u,
    0x04FC0008u, 0x04FCFE06u, 0x02FCFE08u, 0x04FAFE08u, 0x04FC0408u, 0x04FC0206u, 0x02FC0208u, 0x04FA0208u, 0x06FA0206u, 0x06FA0004u, 0x04FA0006u, 0x06F80006u, 0x06FE0206u, 0x06FE0004u, 0x04FE0006u, 0x06FC0006u,
    0x04000408u, 0x04000206u, 0x02000208u, 0x04FE0208u, 0x04000808u, 0x04000606u, 0x02000608u, 0x04FE0608u, 0x06FE0606u, 0x06FE0404u, 0x04FE0406u, 0x06FC0406u, 0x06020606u, 0x06020404u, 0x04020406u, 0x06000406u,
    0x00FC0408u, 0x00FC0206u, 0xFEFC0208u, 0x00FA0208u, 0x00FC0808u, 0x00FC0606u, 0xFEFC0608u, 0x00FA0608u, 0x02FA0606u, 0x02FA0404u, 0x00FA0406u, 0x02F80406u, 0x02FE0606u, 0x02FE0404u, 0x00FE0406u, 0x02FC0406u,
    0xFCFC0404u, 0xFCFC0202u, 0xFAFC0204u, 0xFCFA0204u, 0xFCFC0804u, 0xFCFC0602u, 0xFAFC0604u, 0xFCFA0604u, 0xFEFA0602u, 0xFEFA0400u, 0xFCFA0402u, 0xFEF80402u, 0xFEFE0602u, 0xFEFE0400u, 0xFCFE0402u, 0xFEFC0402u,
    0xFCFC0008u, 0xFCFCFE06u, 0xFAFCFE08u, 0xFCFAFE08u, 0xFCFC0408u, 0xFCFC0206u, 0xFAFC0208u, 0xFCFA0208u, 0xFEFA0206u, 0xFEFA0004u, 0xFCFA0006u, 0xFEF80006u, 0xFEFE0206u, 0xFEFE0004u, 0xFCFE0006u, 0xFEFC0006u,
    0xFC000408u, 0xFC000206u, 0xFA000208u, 0xFCFE0208u, 0xFC000808u, 0xFC000606u, 0xFA000608u, 0xFCFE0608u, 0xFEFE0606u, 0xFEFE0404u, 0xFCFE0406u, 0xFEFC0406u, 0xFE020606u, 0xFE020404u, 0xFC020406u, 0xFE000406u,
    0xF8FC0408u, 0xF8FC0206u, 0xF6FC0208u, 0xF8FA0208u, 0xF8FC0808u, 0xF8FC0606u, 0xF6FC0608u, 0xF8FA0608u, 0xFAFA0606u, 0xFAFA0404u, 0xF8FA0406u, 0xFAF80406u, 0xFAFE0606u, 0xFAFE0404u, 0xF8FE0406u, 0xFAFC0406u,
    0x0404FC04u, 0x0404FA02u, 0x0204FA04u, 0x0402FA04u, 0x04040004u, 0x0404FE02u, 0x0204FE04u, 0x0402FE04u, 0x0602FE02u, 0x0602FC00u, 0x0402FC02u, 0x0600FC02u, 0x0606FE02u, 0x0606FC00u, 0x0406FC02u, 0x0604FC02u,
    0x0404F808u, 0x0404F606u, 0x0204F608u, 0x0402F608u, 0x0404FC08u, 0x0404FA06u, 0x0204FA08u, 0x0402FA08u, 0x0602FA06u, 0x0602F804u, 0x0402F806u, 0x0600F806u, 0x0606FA06u, 0x0606F804u, 0x0406F806u, 0x0604F806u,
    0x0408FC08u, 0x0408FA06u, 0x0208FA08u, 0x0406FA08u, 0x04080008u, 0x0408FE06u, 0x0208FE08u, 0x0406FE08u, 0x0606FE06u, 0x0606FC04u, 0x0406FC06u, 0x0604FC06u, 0x060AFE06u, 0x060AFC04u, 0x040AFC06u, 0x0608FC06u,
    0x0004FC08u, 0x0004FA06u, 0xFE04FA08u, 0x0002FA08u, 0x00040008u, 0x0004FE06u, 0xFE04FE08u, 0x0002FE08u, 0x0202FE06u, 0x0202FC04u, 0x0002FC06u, 0x0200FC06u, 0x0206FE06u, 0x0206FC04u, 0x0006FC06u, 0x0204FC06u,
    0xFC04FC04u, 0xFC04FA02u, 0xFA04FA04u, 0xFC02FA04u, 0xFC040004u, 0xFC04FE02u, 0xFA04FE04u, 0xFC02FE04u, 0xFE02FE02u, 0xFE02FC00u, 0xFC02FC02u, 0xFE00FC02u, 0xFE06FE02u, 0xFE06FC00u, 0xFC06FC02u, 0xFE04FC02u,
    0xFC04F808u, 0xFC04F606u, 0xFA04F608u, 0xFC02F608u, 0xFC04FC08u, 0xFC04FA06u, 0xFA04FA08u, 0xFC02FA08u, 0xFE02FA06u, 0xFE02F804u, 0xFC02F806u, 0xFE00F806u, 0xFE06FA06u, 0xFE06F804u, 0xFC06F806u, 0xFE04F806u,
    0xFC08FC08u, 0xFC08FA06u, 0xFA08FA08u, 0xFC06FA08u, 0xFC080008u, 0xFC08FE06u, 0xFA08FE08u, 0xFC06FE08u, 0xFE06FE06u, 0xFE06FC04u, 0xFC06FC06u, 0xFE04FC06u, 0xFE0AFE06u, 0xFE0AFC04u, 0xFC0AFC06u, 0xFE08FC06u,
    0xF804FC08u, 0xF804FA06u, 0xF604FA08u, 0xF802FA08u, 0xF8040008u, 0xF804FE06u, 0xF604FE08u, 0xF802FE08u, 0xFA02FE06u, 0xFA02FC04u, 0xF802FC06u, 0xFA00FC06u, 0xFA06FE06u, 0xFA06FC04u, 0xF806FC06u, 0xFA04FC06u,
    0x04FCFC04u, 0x04FCFA02u, 0x02FCFA04u, 0x04FAFA04u, 0x04FC0004u, 0x04FCFE02u, 0x02FCFE04u, 0x04FAFE04u, 0x06FAFE02u, 0x06FAFC00u, 0x04FAFC02u, 0x06F8FC02u, 0x06FEFE02u, 0x06FEFC00u, 0x04FEFC02u, 0x06FCFC02u,
    0x04FCF808u, 0x04FCF606u, 0x02FCF608u, 0x04FAF608u, 0x04FCFC08u, 0x04FCFA06u, 0x02FCFA08u, 0x04FAFA08u, 0x06FAFA06u, 0x06FAF804u, 0x04FAF806u, 0x06F8F806u, 0x06FEFA06u, 0x06FEF804u, 0x04FEF806u, 0x06FCF806u,
    0x0400FC08u, 0x0400FA06u, 0x0200FA08u, 0x04FEFA08u, 0x04000008u, 0x0400FE06u, 0x0200FE08u, 0x04FEFE08u, 0x06FEFE06u, 0x06FEFC04u, 0x04FEFC06u, 0x06FCFC06u, 0x0602FE06u, 0x0602FC04u, 0x0402FC06u, 0x0600FC06u,
    0x00FCFC08u, 0x00FCFA06u, 0xFEFCFA08u, 0x00FAFA08u, 0x00FC0008u, 0x00FCFE06u, 0xFEFCFE08u, 0x00FAFE08u, 0x02FAFE06u, 0x02FAFC04u, 0x00FAFC06u, 0x02F8FC06u, 0x02FEFE06u, 0x02FEFC04u, 0x00FEFC06u, 0x02FCFC06u,
    0xFCFCFC04u, 0xFCFCFA02u, 0xFAFCFA04u, 0xFCFAFA04u, 0xFCFC0004u, 0xFCFCFE02u, 0xFAFCFE04u, 0xFCFAFE04u, 0xFEFAFE02u, 0xFEFAFC00u, 0xFCFAFC02u, 0xFEF8FC02u, 0xFEFEFE02u, 0xFEFEFC00u, 0xFCFEFC02u, 0xFEFCFC02u,
    0xFCFCF808u, 0xFCFCF606u, 0xFAFCF608u, 0xFCFAF608u, 0xFCFCFC08u, 0xFCFCFA06u, 0xFAFCFA08u, 0xFCFAFA08u, 0xFEFAFA06u, 0xFEFAF804u, 0xFCFAF806u, 0xFEF8F806u, 0xFEFEFA06u, 0xFEFEF804u, 0xFCFEF806u, 0xFEFCF806u,
    0xFC00FC08u, 0xFC00FA06u, 0xFA00FA08u, 0xFCFEFA08u, 0xFC000008u, 0xFC00FE06u, 0xFA00FE08u, 0xFCFEFE08u, 0xFEFEFE06u, 0xFEFEFC04u, 0xFCFEFC06u, 0xFEFCFC06u, 0xFE02FE06u, 0xFE02FC04u, 0xFC02FC06u, 0xFE00FC06u,
    0xF8FCFC08u, 0xF8FCFA06u, 0xF6FCFA08u, 0xF8FAFA08u, 0xF8FC0008u, 0xF8FCFE06u, 0xF6FCFE08u, 0xF8FAFE08u, 0xFAFAFE06u, 0xFAFAFC04u, 0xF8FAFC06u, 0xFAF8FC06u, 0xFAFEFE06u, 0xFAFEFC04u, 0xF8FEFC06u, 0xFAFCFC06u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

__device__ __align__(16) const uint32_t ETWIST_HT_T3_I8X4[512] = {
    0x0000FC04u, 0x00000404u, 0xFC040000u, 0x04040000u, 0x00040004u, 0xFC000004u, 0x04000004u, 0x00FC0004u, 0x0004FC00u, 0xFC00FC00u, 0x0400FC00u, 0x00FCFC00u, 0x000004FCu, 0x0000FCFCu, 0x04FC0000u, 0xFCFC0000u,
    0x00FC00FCu, 0x040000FCu, 0xFC0000FCu, 0x000400FCu, 0x00FC0400u, 0x04000400u, 0xFC000400u, 0x00040400u, 0x000000F8u, 0x0000F800u, 0x00F80000u, 0xF8000000u, 0xFCFCFCFCu, 0x04FCFCFCu, 0xFC04FCFCu, 0x0404FCFCu,
    0xFCFC04FCu, 0x04FC04FCu, 0xFC0404FCu, 0x040404FCu, 0x00000008u, 0x00000800u, 0x00080000u, 0x08000000u, 0x04040404u, 0xFC040404u, 0x04FC0404u, 0xFCFC0404u, 0x0404FC04u, 0xFC04FC04u, 0x04FCFC04u, 0xFCFCFC04u,
    0x0000F808u, 0x00000808u, 0xF8080000u, 0x08080000u, 0x00080008u, 0xF8000008u, 0x08000008u, 0x00F80008u, 0x0008F800u, 0xF800F800u, 0x0800F800u, 0x00F8F800u, 0x000008F8u, 0x0000F8F8u, 0x08F80000u, 0xF8F80000u,
    0x00F800F8u, 0x080000F8u, 0xF80000F8u, 0x000800F8u, 0x00F80800u, 0x08000800u, 0xF8000800u, 0x00080800u, 0x000000F0u, 0x0000F000u, 0x00F00000u, 0xF0000000u, 0xF8F8F8F8u, 0x08F8F8F8u, 0xF808F8F8u, 0x0808F8F8u,
    0xF8F808F8u, 0x08F808F8u, 0xF80808F8u, 0x080808F8u, 0x00000010u, 0x00001000u, 0x00100000u, 0x10000000u, 0x08080808u, 0xF8080808u, 0x08F80808u, 0xF8F80808u, 0x0808F808u, 0xF808F808u, 0x08F8F808u, 0xF8F8F808u,
    0x0000F010u, 0x00001010u, 0xF0100000u, 0x10100000u, 0x00100010u, 0xF0000010u, 0x10000010u, 0x00F00010u, 0x0010F000u, 0xF000F000u, 0x1000F000u, 0x00F0F000u, 0x000010F0u, 0x0000F0F0u, 0x10F00000u, 0xF0F00000u,
    0x00F000F0u, 0x100000F0u, 0xF00000F0u, 0x001000F0u, 0x00F01000u, 0x10001000u, 0xF0001000u, 0x00101000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000002u, 0x01010101u, 0xFF010101u, 0x0000FEFEu, 0x0000FE00u, 0x0101FFFFu, 0xFF01FFFFu, 0xFE00FE00u, 0xFE00FE02u, 0xFF01FF01u, 0xFD01FF01u, 0x00FEFE00u, 0x00FEFE02u, 0x01FFFF01u, 0xFFFFFF01u,
    0x00000400u, 0x00000402u, 0x01010501u, 0xFF010501u, 0x000002FEu, 0x00000200u, 0x010103FFu, 0xFF0103FFu, 0xFE000200u, 0xFE000202u, 0xFF010301u, 0xFD010301u, 0x00FE0200u, 0x00FE0202u, 0x01FF0301u, 0xFFFF0301u,
    0x02FE02FEu, 0x02FE0200u, 0x03FF03FFu, 0x01FF03FFu, 0x02FE00FCu, 0x02FE00FEu, 0x03FF01FDu, 0x01FF01FDu, 0x00FE00FEu, 0x00FE0000u, 0x01FF01FFu, 0xFFFF01FFu, 0x02FC00FEu, 0x02FC0000u, 0x03FD01FFu, 0x01FD01FFu,
    0x020202FEu, 0x02020200u, 0x030303FFu, 0x010303FFu, 0x020200FCu, 0x020200FEu, 0x030301FDu, 0x010301FDu, 0x000200FEu, 0x00020000u, 0x010301FFu, 0xFF0301FFu, 0x020000FEu, 0x02000000u, 0x030101FFu, 0x010101FFu,
    0x00000000u, 0x0000FEFEu, 0xFE00FE00u, 0x00FEFE00u, 0x00000400u, 0x000002FEu, 0xFE000200u, 0x00FE0200u, 0x02FE02FEu, 0x02FE00FCu, 0x00FE00FEu, 0x02FC00FEu, 0x020202FEu, 0x020200FCu, 0x000200FEu, 0x020000FEu,
    0x0000FC04u, 0x0000FA02u, 0xFE00FA04u, 0x00FEFA04u, 0x00000004u, 0x0000FE02u, 0xFE00FE04u, 0x00FEFE04u, 0x02FEFE02u, 0x02FEFC00u, 0x00FEFC02u, 0x02FCFC02u, 0x0202FE02u, 0x0202FC00u, 0x0002FC02u, 0x0200FC02u,
    0x00040004u, 0x0004FE02u, 0xFE04FE04u, 0x0002FE04u, 0x00040404u, 0x00040202u, 0xFE040204u, 0x00020204u, 0x02020202u, 0x02020000u, 0x00020002u, 0x02000002u, 0x02060202u, 0x02060000u, 0x00060002u, 0x02040002u,
    0xFC000004u, 0xFC00FE02u, 0xFA00FE04u, 0xFCFEFE04u, 0xFC000404u, 0xFC000202u, 0xFA000204u, 0xFCFE0204u, 0xFEFE0202u, 0xFEFE0000u, 0xFCFE0002u, 0xFEFC0002u, 0xFE020202u, 0xFE020000u, 0xFC020002u, 0xFE000002u,
    0x00000000u, 0x00000004u, 0x02020202u, 0xFE020202u, 0x0000FCFCu, 0x0000FC00u, 0x0202FEFEu, 0xFE02FEFEu, 0xFC00FC00u, 0xFC00FC04u, 0xFE02FE02u, 0xFA02FE02u, 0x00FCFC00u, 0x00FCFC04u, 0x02FEFE02u, 0xFEFEFE02u,
    0x00000800u, 0x00000804u, 0x02020A02u, 0xFE020A02u, 0x000004FCu, 0x00000400u, 0x020206FEu, 0xFE0206FEu, 0xFC000400u, 0xFC000404u, 0xFE020602u, 0xFA020602u, 0x00FC0400u, 0x00FC0404u, 0x02FE0602u, 0xFEFE0602u,
    0x04FC04FCu, 0x04FC0400u, 0x06FE06FEu, 0x02FE06FEu, 0x04FC00F8u, 0x04FC00FCu, 0x06FE02FAu, 0x02FE02FAu, 0x00FC00FCu, 0x00FC0000u, 0x02FE02FEu, 0xFEFE02FEu, 0x04F800FCu, 0x04F80000u, 0x06FA02FEu, 0x02FA02FEu,
    0x040404FCu, 0x04040400u, 0x060606FEu, 0x020606FEu, 0x040400F8u, 0x040400FCu, 0x060602FAu, 0x020602FAu, 0x000400FCu, 0x00040000u, 0x020602FEu, 0xFE0602FEu, 0x040000FCu, 0x04000000u, 0x060202FEu, 0x020202FEu,
    0x00000000u, 0x0000FCFCu, 0xFC00FC00u, 0x00FCFC00u, 0x00000800u, 0x000004FCu, 0xFC000400u, 0x00FC0400u, 0x04FC04FCu, 0x04FC00F8u, 0x00FC00FCu, 0x04F800FCu, 0x040404FCu, 0x040400F8u, 0x000400FCu, 0x040000FCu,
    0x0000F808u, 0x0000F404u, 0xFC00F408u, 0x00FCF408u, 0x00000008u, 0x0000FC04u, 0xFC00FC08u, 0x00FCFC08u, 0x04FCFC04u, 0x04FCF800u, 0x00FCF804u, 0x04F8F804u, 0x0404FC04u, 0x0404F800u, 0x0004F804u, 0x0400F804u,
    0x00080008u, 0x0008FC04u, 0xFC08FC08u, 0x0004FC08u, 0x00080808u, 0x00080404u, 0xFC080408u, 0x00040408u, 0x04040404u, 0x04040000u, 0x00040004u, 0x04000004u, 0x040C0404u, 0x040C0000u, 0x000C0004u, 0x04080004u,
    0xF8000008u, 0xF800FC04u, 0xF400FC08u, 0xF8FCFC08u, 0xF8000808u, 0xF8000404u, 0xF4000408u, 0xF8FC0408u, 0xFCFC0404u, 0xFCFC0000u, 0xF8FC0004u, 0xFCF80004u, 0xFC040404u, 0xFC040000u, 0xF8040004u, 0xFC000004u,
    0x00000000u, 0x00000008u, 0x04040404u, 0xFC040404u, 0x0000F8F8u, 0x0000F800u, 0x0404FCFCu, 0xFC04FCFCu, 0xF800F800u, 0xF800F808u, 0xFC04FC04u, 0xF404FC04u, 0x00F8F800u, 0x00F8F808u, 0x04FCFC04u, 0xFCFCFC04u,
    0x00001000u, 0x00001008u, 0x04041404u, 0xFC041404u, 0x000008F8u, 0x00000800u, 0x04040CFCu, 0xFC040CFCu, 0xF8000800u, 0xF8000808u, 0xFC040C04u, 0xF4040C04u, 0x00F80800u, 0x00F80808u, 0x04FC0C04u, 0xFCFC0C04u,
    0x08F808F8u, 0x08F80800u, 0x0CFC0CFCu, 0x04FC0CFCu, 0x08F800F0u, 0x08F800F8u, 0x0CFC04F4u, 0x04FC04F4u, 0x00F800F8u, 0x00F80000u, 0x04FC04FCu, 0xFCFC04FCu, 0x08F000F8u, 0x08F00000u, 0x0CF404FCu, 0x04F404FCu,
    0x080808F8u, 0x08080800u, 0x0C0C0CFCu, 0x040C0CFCu, 0x080800F0u, 0x080800F8u, 0x0C0C04F4u, 0x040C04F4u, 0x000800F8u, 0x00080000u, 0x040C04FCu, 0xFC0C04FCu, 0x080000F8u, 0x08000000u, 0x0C0404FCu, 0x040404FCu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

// Safe SWAR 4x int8 bytewise addition (exact mod-256 per lane, zero cross-byte carries, SM70..SM100).
__device__ __forceinline__ uint32_t add_i8x4_u32(uint32_t a, uint32_t b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

// Exact signed int8x4 octave shift by oct in {0, 1, 2} (|base_lane| <= 14 => |shifted| <= 56 <= 127).
__device__ __forceinline__ uint32_t etwist_base_shift_i8x4(uint32_t base, uint32_t oct) {
    uint32_t mask = (oct == 0u) ? 0xFFFFFFFFu : ((oct == 1u) ? 0xFEFEFEFEu : 0xFCFCFCFCu);
    return (base << oct) & mask;
}

__device__ __forceinline__ void unpack_c2g_u3(
    uint32_t r0, uint32_t r1, uint32_t r2, bool is_odd,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3
) {
    if (!is_odd) {
        p0 = r0 & 0xFFFFFu;
        p1 = (r0 >> 20u) | ((r1 & 0xFFu) << 12u);
        p2 = (r1 >> 8u) & 0xFFFFFu;
        p3 = (r1 >> 28u) | ((r2 & 0xFFFFu) << 4u);
    } else {
        p0 = (r0 >> 16u) | ((r1 & 0xFu) << 16u);
        p1 = (r1 >> 4u) & 0xFFFFFu;
        p2 = (r1 >> 24u) | ((r2 & 0xFFFu) << 8u);
        p3 = r2 >> 12u;
    }
}

__device__ __forceinline__ void load_c2g_g8(
    const uint8_t* __restrict__ blk,
    uint32_t g,
    uint32_t& p0,
    uint32_t& p1,
    uint32_t& p2,
    uint32_t& p3
) {
    const uint32_t pair20 = (g >> 1u) * 20u;
    const bool is_odd = (g & 1u) != 0u;
    const uint32_t base = pair20 + (is_odd ? 8u : 0u);
    uint32_t r0 = *reinterpret_cast<const uint32_t*>(blk + base);
    uint32_t r1 = *reinterpret_cast<const uint32_t*>(blk + base + 4u);
    uint32_t r2 = *reinterpret_cast<const uint32_t*>(blk + base + 8u);
    unpack_c2g_u3(r0, r1, r2, is_odd, p0, p1, p2, p3);
}

__device__ __forceinline__ void unpack_c3g_u3(
    uint32_t u0, uint32_t u1, uint32_t u2,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3
) {
    p0 = u0 & 0xFFFFFFu;
    p1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    p2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    p3 = u2 >> 8u;
}

__device__ __forceinline__ void load_c3g_g8(
    const uint8_t* __restrict__ blk,
    uint32_t g,
    uint32_t& p0,
    uint32_t& p1,
    uint32_t& p2,
    uint32_t& p3
) {
    const uint32_t base = g * 12u;
    uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + base);
    uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + base + 4u);
    uint32_t u2 = *reinterpret_cast<const uint32_t*>(blk + base + 8u);
    unpack_c3g_u3(u0, u1, u2, p0, p1, p2, p3);
}

// Decode E2-Twist: 1-cycle LDS from 8 KB flat DecodePolyLutSmem<102u>.
__device__ __forceinline__ void decode_c2g_pair_smem(
    uint32_t p,
    const uint32_t* lut,
    uint32_t& w0,
    uint32_t& w1
) {
    uint32_t idx0 = ((p & 0x7Fu) << 4u) | ((p >> 14u) & 0xFu);
    uint32_t idx1 = ((p >> 3u) & 0x7F0u) | ((p >> 14u) & 3u) | ((p >> 16u) & 0xCu);
    w0 = lut[idx0];
    w1 = lut[idx1];
}

// Prefill E2-Twist: 1-cycle LDS + 2-cycle octave shift from 3.06 KB PolyLutSmem<102u>.
__device__ __forceinline__ void decode_c2g_pair_base_smem(
    uint32_t p,
    const uint32_t* base_lut,
    uint32_t& w0,
    uint32_t& w1
) {
    uint32_t h0 = p & 0x7Fu;
    uint32_t h1 = (p >> 7u) & 0x7Fu;
    uint32_t t0 = (p >> 14u) & 0xFu;
    uint32_t t1 = ((p >> 14u) & 3u) | ((p >> 16u) & 0xCu);
    uint32_t oct0 = (h0 >= 96u) ? 2u : ((h0 >= 48u) ? 1u : 0u);
    uint32_t oct1 = (h1 >= 96u) ? 2u : ((h1 >= 48u) ? 1u : 0u);
    uint32_t bh0 = (h0 >= 120u) ? 48u : (h0 - oct0 * 48u);
    uint32_t bh1 = (h1 >= 120u) ? 48u : (h1 - oct1 * 48u);
    w0 = etwist_base_shift_i8x4(base_lut[(bh0 << 4u) | t0], oct0);
    w1 = etwist_base_shift_i8x4(base_lut[(bh1 << 4u) | t1], oct1);
}

__device__ __forceinline__ uint32_t decode_c2g_half_base_smem(
    uint32_t p,
    uint32_t second,
    const uint32_t* base_lut
) {
    uint32_t h = second ? ((p >> 7u) & 0x7Fu) : (p & 0x7Fu);
    uint32_t t = second ? (((p >> 14u) & 3u) | ((p >> 16u) & 0xCu)) : ((p >> 14u) & 0xFu);
    uint32_t oct = (h >= 96u) ? 2u : ((h >= 48u) ? 1u : 0u);
    uint32_t bh = (h >= 120u) ? 48u : (h - oct * 48u);
    return etwist_base_shift_i8x4(base_lut[(bh << 4u) | t], oct);
}

__device__ __forceinline__ uint32_t decode_c2g_half_ldg(uint32_t p, uint32_t second) {
    uint32_t idx = second
        ? (((p >> 3u) & 0x7F0u) | ((p >> 14u) & 3u) | ((p >> 16u) & 0xCu))
        : (((p & 0x7Fu) << 4u) | ((p >> 14u) & 0xFu));
    return __ldg(&ETWIST_FULL_T2_I8X4[idx]);
}

// Decode E3-Twist: 1-cycle LDS + 2-cycle octave shift from 12.25 KB DecodePolyLutSmem<103u>.
__device__ __forceinline__ void decode_c3g_pair_base_smem(
    uint32_t p,
    const uint32_t* base_lut,
    uint32_t& w0,
    uint32_t& w1
) {
    uint32_t h0 = p & 0x7Fu;
    uint32_t h1 = (p >> 7u) & 0x7Fu;
    uint32_t t0 = (p >> 14u) & 0x3Fu;
    uint32_t t1 = ((p >> 14u) & 3u) | ((p >> 18u) & 0x3Cu);
    uint32_t oct0 = (h0 >= 96u) ? 2u : ((h0 >= 48u) ? 1u : 0u);
    uint32_t oct1 = (h1 >= 96u) ? 2u : ((h1 >= 48u) ? 1u : 0u);
    uint32_t bh0 = (h0 >= 120u) ? 48u : (h0 - oct0 * 48u);
    uint32_t bh1 = (h1 >= 120u) ? 48u : (h1 - oct1 * 48u);
    w0 = etwist_base_shift_i8x4(base_lut[(bh0 << 6u) | t0], oct0);
    w1 = etwist_base_shift_i8x4(base_lut[(bh1 << 6u) | t1], oct1);
}

// Prefill E3-Twist: compact 2 KB PolyLutSmem<103u> [head(128) | tail(384)] keeping imma64 <= 43 KB.
__device__ __forceinline__ void decode_c3g_pair_ht_smem(
    uint32_t p,
    const uint32_t* ht_lut,
    uint32_t& w0,
    uint32_t& w1
) {
    const uint32_t* head = ht_lut;
    const uint32_t* tail = ht_lut + 128u;
    uint32_t h0 = p & 0x7Fu;
    uint32_t h1 = (p >> 7u) & 0x7Fu;
    uint32_t t0 = (p >> 14u) & 0x3Fu;
    uint32_t t1 = ((p >> 14u) & 3u) | ((p >> 18u) & 0x3Cu);
    uint32_t s0 = (h0 * 171u) >> 12u;
    uint32_t s1 = (h1 * 171u) >> 12u;
    w0 = add_i8x4_u32(head[h0], tail[(s0 << 6u) | t0]);
    w1 = add_i8x4_u32(head[h1], tail[(s1 << 6u) | t1]);
}

__device__ __forceinline__ uint32_t decode_c3g_half_ht_smem(
    uint32_t p,
    uint32_t second,
    const uint32_t* ht_lut
) {
    const uint32_t* head = ht_lut;
    const uint32_t* tail = ht_lut + 128u;
    uint32_t h = second ? ((p >> 7u) & 0x7Fu) : (p & 0x7Fu);
    uint32_t t = second ? (((p >> 14u) & 3u) | ((p >> 18u) & 0x3Cu)) : ((p >> 14u) & 0x3Fu);
    uint32_t s = (h * 171u) >> 12u;
    return add_i8x4_u32(head[h], tail[(s << 6u) | t]);
}

__device__ __forceinline__ uint32_t decode_c3g_half_base_ldg(uint32_t p, uint32_t second) {
    uint32_t h = second ? ((p >> 7u) & 0x7Fu) : (p & 0x7Fu);
    uint32_t t = second ? (((p >> 14u) & 3u) | ((p >> 18u) & 0x3Cu)) : ((p >> 14u) & 0x3Fu);
    uint32_t oct = (h >= 96u) ? 2u : ((h >= 48u) ? 1u : 0u);
    uint32_t bh = (h >= 120u) ? 48u : (h - oct * 48u);
    return etwist_base_shift_i8x4(__ldg(&ETWIST_BASE_T3_I8X4[(bh << 6u) | t]), oct);
}

__device__ __forceinline__ uint32_t f24_idx_from_blk(const uint8_t* blk, uint32_t c) {
    uint32_t grp = c >> 2;
    uint32_t rem = c & 3u;
    const uint8_t* p = blk + grp * 3u;
    uint32_t packed = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
    return (packed >> (rem * 6u)) & 63u;
}

__device__ __forceinline__ void load_f24_g8(
    const uint8_t* __restrict__ blk,
    uint32_t g,
    uint32_t& w_lo,
    uint32_t& w_hi
) {
    const uint16_t* hp = reinterpret_cast<const uint16_t*>(blk + g * 6u);
    uint32_t u0 = uint32_t(hp[0]);
    uint32_t u1 = uint32_t(hp[1]);
    uint32_t u2 = uint32_t(hp[2]);
    w_lo = u0 | ((u1 & 0xFFu) << 16u);
    w_hi = (u1 >> 8u) | (u2 << 8u);
}

// Warp-register F24 antipodal LUT: F24_LUT_I8X4[i + 32] == -F24_LUT_I8X4[i] for all i in 0..31,
// with every int8 coordinate in {-2, -1, 0, +1, +2}, so __vsub4(0u, v) is exact.
// Zero smem, zero bank conflicts, zero global LUT loads inside inner loops!
__device__ __forceinline__ uint32_t load_f24_warp_lut(uint32_t lane) {
    return __ldg(&F24_LUT_I8X4[lane & 31u]);
}

__device__ __forceinline__ uint32_t f24_lut_shfl(uint32_t f24_reg, uint32_t idx) {
    uint32_t v = __shfl_sync(0xFFFFFFFFu, f24_reg, idx & 31u);
    return (idx & 32u) ? __vsub4(0u, v) : v;
}

// Conditional shared-memory LUT for polytope prefill kernels (256 B for F24, 1 KB for F600, 4 B otherwise).
template <uint32_t K_BITS>
struct PolyLutSmem {
    uint32_t dummy;
    __device__ __forceinline__ void load(uint32_t, uint32_t) {}
    __device__ __forceinline__ const uint32_t* ptr() const { return nullptr; }
};

template <>
struct PolyLutSmem<24u> {
    uint32_t lut[64];
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        for (uint32_t i = tid; i < 64u; i += nthreads) {
            lut[i] = __ldg(&F24_LUT_I8X4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return lut; }
};

template <>
struct PolyLutSmem<60u> {
    uint32_t lut[256];
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        for (uint32_t i = tid; i < 256u; i += nthreads) {
            lut[i] = __ldg(&F600_LUT_I8X4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return lut; }
};

template <>
struct PolyLutSmem<102u> {
    uint4 lut4[196]; // 3.06 KB octave-factored base LUT (49 x 16), LDG.128 -> STS.128
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        const uint4* src4 = reinterpret_cast<const uint4*>(ETWIST_BASE_T2_I8X4);
        for (uint32_t i = tid; i < 196u; i += nthreads) {
            lut4[i] = __ldg(&src4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const {
        return reinterpret_cast<const uint32_t*>(lut4);
    }
};

template <>
struct PolyLutSmem<103u> {
    uint4 lut4[128]; // 2 KB compact [head(128) | tail(384)], LDG.128 -> STS.128 (keeps imma64 <= 43 KB)
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        const uint4* src4 = reinterpret_cast<const uint4*>(ETWIST_HT_T3_I8X4);
        for (uint32_t i = tid; i < 128u; i += nthreads) {
            lut4[i] = __ldg(&src4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const {
        return reinterpret_cast<const uint32_t*>(lut4);
    }
};

// Conditional shared-memory LUT for decode matvec kernels:
//   256 B F24, 1 KB F600, 8 KB E2-Twist (flat), 12.25 KB E3-Twist (octave-factored), 4 B otherwise.
template <uint32_t K_BITS>
struct DecodePolyLutSmem {
    uint32_t dummy;
    __device__ __forceinline__ void load(uint32_t, uint32_t) {}
    __device__ __forceinline__ const uint32_t* ptr() const { return nullptr; }
};

template <>
struct DecodePolyLutSmem<24u> {
    uint32_t lut[64];
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        for (uint32_t i = tid; i < 64u; i += nthreads) {
            lut[i] = __ldg(&F24_LUT_I8X4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return lut; }
};

template <>
struct DecodePolyLutSmem<60u> {
    uint32_t lut[256];
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        for (uint32_t i = tid; i < 256u; i += nthreads) {
            lut[i] = __ldg(&F600_LUT_I8X4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return lut; }
};

template <>
struct DecodePolyLutSmem<102u> {
    uint4 lut4[512]; // 8 KB flat full LUT: index = (h << 4) | t (16B aligned by uint4)
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        const uint4* src4 = reinterpret_cast<const uint4*>(ETWIST_FULL_T2_I8X4);
        for (uint32_t i = tid; i < 512u; i += nthreads) {
            lut4[i] = __ldg(&src4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const {
        return reinterpret_cast<const uint32_t*>(lut4);
    }
};

template <>
struct DecodePolyLutSmem<103u> {
    uint4 lut4[784]; // 12.25 KB octave-factored base LUT (49 x 64), LDG.128 -> STS.128
    __device__ __forceinline__ void load(uint32_t tid, uint32_t nthreads) {
        const uint4* src4 = reinterpret_cast<const uint4*>(ETWIST_BASE_T3_I8X4);
        for (uint32_t i = tid; i < 784u; i += nthreads) {
            lut4[i] = __ldg(&src4[i]);
        }
    }
    __device__ __forceinline__ const uint32_t* ptr() const {
        return reinterpret_cast<const uint32_t*>(lut4);
    }
};

__device__ __forceinline__ void i8x4_to_half4(uint32_t w4, float w_sc, __half* dst) {
    int32_t w0 = int8_t(w4 & 0xFFu);
    int32_t w1 = int8_t((w4 >> 8u) & 0xFFu);
    int32_t w2 = int8_t((w4 >> 16u) & 0xFFu);
    int32_t w3 = int8_t((w4 >> 24u) & 0xFFu);
    __half2 h0 = __floats2half2_rn(float(w0) * w_sc, float(w1) * w_sc);
    __half2 h1 = __floats2half2_rn(float(w2) * w_sc, float(w3) * w_sc);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst) = packed;
}

// =============================================================================
// 1. RMSNorm + RHT-64 + Per-Group Quantization Kernels
// =============================================================================

__global__ void twindragon_rmsnorm_rht64_quant_x(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int8_t* __restrict__ signs,
    float* __restrict__ x_norm_out,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    FusedRmsRhtQuantParams p
) {
    const uint32_t tok  = blockIdx.y;
    const uint32_t dim  = p.dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t n_sg = blockDim.x >> 5;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t idx4  = tid;

    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(tok) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(w);

    float4 v = x4[idx4];
    float ss = warp_sum(dot4(v, v));

    __shared__ float sg_sums[32];
    if (lane == 0u) sg_sums[sg_id] = ss;
    __syncthreads();

    if (sg_id == 0u) {
        float val = (lane < n_sg) ? sg_sums[lane] : 0.0f;
        float total = warp_sum(val);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + p.eps);
    }
    __syncthreads();

    const float inv_rms = sg_sums[0];
    float4 wv = w4[idx4];
    v = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y,
                    v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
    if (p.write_norm != 0u) {
        *reinterpret_cast<float4*>(x_norm_out + size_t(tok) * dim + idx4 * 4u) = v;
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + idx4 * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, sg_id, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * dim + idx4 * 4u) = q4_out;
}

__global__ void twindragon_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    RmsNormParams p
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* x_tok = x + size_t(tok) * p.dim;
    float* out_tok = out + size_t(tok) * p.dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += blockDim.x) {
        float v = x_tok[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = ss;
    __syncthreads();

    if (sg_id == 0u) {
        uint32_t n_sg = blockDim.x >> 5;
        float val = (lane < n_sg) ? sg_sums[lane] : 0.0f;
        float total = warp_sum(val);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(p.dim) + p.eps);
    }
    __syncthreads();

    float inv_rms = sg_sums[0];
    for (uint32_t i = tid; i < p.dim; i += blockDim.x) {
        out_tok[i] = x_tok[i] * inv_rms * w[i];
    }
}

__global__ void twindragon_rht64_quant_x(
    const float* __restrict__ x_in,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    RhtQuantParams p
) {
    const uint32_t tile = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t base = tile * 128u;
    if (base >= p.cols) return;

    const bool valid = (base + tid) < p.cols;
    const float* x_tok = x_in + size_t(tok) * p.cols;
    int8_t* q8_tok     = x_q8 + size_t(tok) * p.cols;
    float* sc_tok      = x_scales + size_t(tok) * p.num_groups;

    float val = valid ? x_tok[base + tid] : 0.0f;
    if (p.has_rht != 0u) {
        val *= valid ? float(signs[base + tid]) : 0.0f;
        float b1  = __shfl_xor_sync(0xFFFFFFFFu, val, 1);  val = ((lane & 1u)  == 0u) ? (val + b1)  : (b1  - val);
        float b2  = __shfl_xor_sync(0xFFFFFFFFu, val, 2);  val = ((lane & 2u)  == 0u) ? (val + b2)  : (b2  - val);
        float b4  = __shfl_xor_sync(0xFFFFFFFFu, val, 4);  val = ((lane & 4u)  == 0u) ? (val + b4)  : (b4  - val);
        float b8  = __shfl_xor_sync(0xFFFFFFFFu, val, 8);  val = ((lane & 8u)  == 0u) ? (val + b8)  : (b8  - val);
        float b16 = __shfl_xor_sync(0xFFFFFFFFu, val, 16); val = ((lane & 16u) == 0u) ? (val + b16) : (b16 - val);
        __shared__ float s_buf[128];
        s_buf[tid] = val;
        __syncthreads();
        float b32 = s_buf[tid ^ 32u];
        val = ((tid & 32u) == 0u) ? (val + b32) : (b32 - val);
        val *= 0.125f;
    }

    if (p.group_elems == 32u) {
        float amax = warp_max(fabsf(val));
        float sc = amax / p.qmax;
        uint32_t gid = tile * 4u + sg_id;
        if (lane == 0u && gid < p.num_groups) sc_tok[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    } else if (p.group_elems == 64u) {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        uint32_t half = tid >> 6;
        float amax = fmaxf(sg_amax[half * 2u], sg_amax[half * 2u + 1u]);
        float sc = amax / p.qmax;
        uint32_t gid = tile * 2u + half;
        if ((tid & 63u) == 0u && gid < p.num_groups) sc_tok[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    } else {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        float amax = fmaxf(fmaxf(sg_amax[0], sg_amax[1]), fmaxf(sg_amax[2], sg_amax[3]));
        float sc = amax / p.qmax;
        if (tid == 0u && tile < p.num_groups) sc_tok[tile] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    }
}

__global__ void twindragon_swiglu_rht64_quant_x(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    RhtQuantParams p
) {
    const uint32_t tile = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t base = tile * 128u;
    if (base >= p.cols) return;

    const bool valid = (base + tid) < p.cols;
    const size_t tok_off = size_t(tok) * p.cols;
    float g = valid ? gate[tok_off + base + tid] : 0.0f;
    float u = valid ? up[tok_off + base + tid] : 0.0f;
    float val = valid ? ((g / (1.0f + expf(-g))) * u) : 0.0f;

    if (p.has_rht != 0u) {
        val *= valid ? float(signs[base + tid]) : 0.0f;
        float b1  = __shfl_xor_sync(0xFFFFFFFFu, val, 1);  val = ((lane & 1u)  == 0u) ? (val + b1)  : (b1  - val);
        float b2  = __shfl_xor_sync(0xFFFFFFFFu, val, 2);  val = ((lane & 2u)  == 0u) ? (val + b2)  : (b2  - val);
        float b4  = __shfl_xor_sync(0xFFFFFFFFu, val, 4);  val = ((lane & 4u)  == 0u) ? (val + b4)  : (b4  - val);
        float b8  = __shfl_xor_sync(0xFFFFFFFFu, val, 8);  val = ((lane & 8u)  == 0u) ? (val + b8)  : (b8  - val);
        float b16 = __shfl_xor_sync(0xFFFFFFFFu, val, 16); val = ((lane & 16u) == 0u) ? (val + b16) : (b16 - val);
        __shared__ float s_buf[128];
        s_buf[tid] = val;
        __syncthreads();
        float b32 = s_buf[tid ^ 32u];
        val = ((tid & 32u) == 0u) ? (val + b32) : (b32 - val);
        val *= 0.125f;
    }

    int8_t* q8_tok = x_q8 + tok_off;
    float* sc_tok  = x_scales + size_t(tok) * p.num_groups;

    if (p.group_elems == 32u) {
        float amax = warp_max(fabsf(val));
        float sc = amax / p.qmax;
        uint32_t gid = tile * 4u + sg_id;
        if (lane == 0u && gid < p.num_groups) sc_tok[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    } else if (p.group_elems == 64u) {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        uint32_t half = tid >> 6;
        float amax = fmaxf(sg_amax[half * 2u], sg_amax[half * 2u + 1u]);
        float sc = amax / p.qmax;
        uint32_t gid = tile * 2u + half;
        if ((tid & 63u) == 0u && gid < p.num_groups) sc_tok[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    } else {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        float amax = fmaxf(fmaxf(sg_amax[0], sg_amax[1]), fmaxf(sg_amax[2], sg_amax[3]));
        float sc = amax / p.qmax;
        if (tid == 0u && tile < p.num_groups) sc_tok[tile] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_tok[base + tid] = static_cast<int8_t>(q);
        }
    }
}

// =============================================================================
// 2. Hardware `__dp4a` H-Twist Block Dot (K=2/3/4/5, A7 & A8 exact!)
//    Uses exact algebraic adjoint:
//      dot(2*u - M, x0)     = 2*dp4a(u, x0)    - M*(x0+x1+x2+x3)        (tw == 0)
//      dot(T(2*u - M), x0)  = 2*dp4a(T(u), x0) - M*(-2*(x1+x3))         (tw == 1)
//    For ALL K in {2,3,4,5}, u in [0,31] => T(u) in [-62, +31] fits in int8_t!
// =============================================================================

__device__ __forceinline__ void make_x_dp4a(
    int32_t x_packed,
    int32_t& sum0,
    int32_t& sum1
) {
    sum0 = __dp4a(0x01010101, x_packed, 0);
    sum1 = __dp4a(static_cast<int32_t>(0xFE00FE00u), x_packed, 0);
}

__device__ __forceinline__ int32_t twist_u32_to_i8x4(uint32_t u) {
    // SWAR exact twist for u_i in [0, 31]:
    //   lo byte of each 16b lane: (b - a) & 0xFF
    //   hi byte of each 16b lane: (-(a + b)) & 0xFF
    uint32_t even = u & 0x00FF00FFu;
    uint32_t odd  = (u >> 8) & 0x00FF00FFu;
    uint32_t lo   = (0x01000100u + odd - even) & 0x00FF00FFu;
    uint32_t hi   = (0x01000100u - (even + odd)) & 0x00FF00FFu;
    return static_cast<int32_t>(lo | (hi << 8));
}

__device__ __forceinline__ void accum_dp4a(
    uint32_t u_packed, uint32_t tw,
    int32_t x_packed, int32_t sum0, int32_t sum1,
    int32_t& u_acc, int32_t& b_acc
) {
    int32_t w_i8x4 = (tw != 0u) ? twist_u32_to_i8x4(u_packed) : static_cast<int32_t>(u_packed);
    u_acc = __dp4a(w_i8x4, x_packed, u_acc);
    b_acc += (tw != 0u) ? sum1 : sum0;
}

template <uint32_t K_BITS>
__device__ __forceinline__ void htwist_block_dot2(
    const uint8_t* __restrict__ blk0,
    const uint8_t* __restrict__ blk1,
    const int32_t* __restrict__ xb,
    uint32_t g,
    int32_t& s0,
    int32_t& s1,
    const uint32_t* s_poly = nullptr
) {
    int32_t u0 = 0, u1 = 0;
    int32_t b0 = 0, b1 = 0;

    if constexpr (K_BITS == 4u) {
        uint32_t tw0 = uint32_t(blk0[128u + g]);
        uint32_t tw1 = uint32_t(blk1[128u + g]);
        const uint2* p0 = reinterpret_cast<const uint2*>(blk0 + g * 16u);
        const uint2* p1 = reinterpret_cast<const uint2*>(blk1 + g * 16u);
        uint2 a_lo = p0[0], a_hi = p0[1];
        uint2 b_lo = p1[0], b_hi = p1[1];
        uint32_t ra_arr[4] = { a_lo.x, a_lo.y, a_hi.x, a_hi.y };
        uint32_t rb_arr[4] = { b_lo.x, b_lo.y, b_hi.x, b_hi.y };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t ra = ra_arr[c], rb = rb_arr[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a(ra & 0x0F0F0F0Fu, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a(rb & 0x0F0F0F0Fu, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((ra >> 4u) & 0x0F0F0F0Fu, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((rb >> 4u) & 0x0F0F0F0Fu, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
        }
        s0 = (u0 << 1) - 15 * b0;
        s1 = (u1 << 1) - 15 * b1;
    } else if constexpr (K_BITS == 5u) {
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[160u + g]);
        uint32_t tw1 = uint32_t(blk1[160u + g]);
        const uint2* p0  = reinterpret_cast<const uint2*>(blk0 + g * 16u);
        const uint2* p1  = reinterpret_cast<const uint2*>(blk1 + g * 16u);
        const uint2* hp0 = reinterpret_cast<const uint2*>(blk0 + 128u + h_idx * 16u);
        const uint2* hp1 = reinterpret_cast<const uint2*>(blk1 + 128u + h_idx * 16u);
        uint2 a0 = p0[0], a1 = p0[1], b0v = p1[0], b1v = p1[1];
        uint2 ha0 = hp0[0], ha1 = hp0[1], hb0 = hp1[0], hb1 = hp1[1];
        uint32_t ra_arr[4] = { a0.x, a0.y, a1.x, a1.y };
        uint32_t rb_arr[4] = { b0v.x, b0v.y, b1v.x, b1v.y };
        uint32_t qa_arr[4] = { ha0.x, ha0.y, ha1.x, ha1.y };
        uint32_t qb_arr[4] = { hb0.x, hb0.y, hb1.x, hb1.y };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t ra = ra_arr[c], rb = rb_arr[c];
            uint32_t qa = qa_arr[c], qb = qb_arr[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((ra & 0x0F0F0F0Fu) | (((qa >> sh_h0) & 0x01010101u) << 4u), (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((rb & 0x0F0F0F0Fu) | (((qb >> sh_h0) & 0x01010101u) << 4u), (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a(((ra >> 4u) & 0x0F0F0F0Fu) | (((qa >> sh_h1) & 0x01010101u) << 4u), (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a(((rb >> 4u) & 0x0F0F0F0Fu) | (((qb >> sh_h1) & 0x01010101u) << 4u), (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
        }
        s0 = (u0 << 1) - 31 * b0;
        s1 = (u1 << 1) - 31 * b1;
    } else if constexpr (K_BITS == 1u) {
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[32u + g]);
        uint32_t tw1 = uint32_t(blk1[32u + g]);
        const uint2* hp0 = reinterpret_cast<const uint2*>(blk0 + h_idx * 16u);
        const uint2* hp1 = reinterpret_cast<const uint2*>(blk1 + h_idx * 16u);
        uint2 ha0 = hp0[0], ha1 = hp0[1], hb0 = hp1[0], hb1 = hp1[1];
        uint32_t qa_arr[4] = { ha0.x, ha0.y, ha1.x, ha1.y };
        uint32_t qb_arr[4] = { hb0.x, hb0.y, hb1.x, hb1.y };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t qa = qa_arr[c], qb = qb_arr[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((qa >> sh_h0) & 0x01010101u, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((qb >> sh_h0) & 0x01010101u, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((qa >> sh_h1) & 0x01010101u, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((qb >> sh_h1) & 0x01010101u, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
        }
        s0 = (u0 << 1) - b0;
        s1 = (u1 << 1) - b1;
    } else if constexpr (K_BITS == 24u) {
        uint32_t w0_lo, w0_hi, w1_lo, w1_hi;
        load_f24_g8(blk0, g, w0_lo, w0_hi);
        load_f24_g8(blk1, g, w1_lo, w1_hi);
        int32_t a0 = 0, a1 = 0;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sh = c * 6u;
            int32_t xlo = xb[c], xhi = xb[c + 4u];
            a0 = __dp4a(int32_t(s_poly[(w0_lo >> sh) & 63u]), xlo, a0);
            a1 = __dp4a(int32_t(s_poly[(w1_lo >> sh) & 63u]), xlo, a1);
            a0 = __dp4a(int32_t(s_poly[(w0_hi >> sh) & 63u]), xhi, a0);
            a1 = __dp4a(int32_t(s_poly[(w1_hi >> sh) & 63u]), xhi, a1);
        }
        s0 = a0; s1 = a1;
    } else if constexpr (K_BITS == 60u) {
        uint2 r0 = *reinterpret_cast<const uint2*>(blk0 + g * 8u);
        uint2 r1 = *reinterpret_cast<const uint2*>(blk1 + g * 8u);
        int32_t a0 = 0, a1 = 0;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sh = c * 8u;
            int32_t xlo = xb[c], xhi = xb[c + 4u];
            a0 = __dp4a(int32_t(s_poly[(r0.x >> sh) & 255u]), xlo, a0);
            a1 = __dp4a(int32_t(s_poly[(r1.x >> sh) & 255u]), xlo, a1);
            a0 = __dp4a(int32_t(s_poly[(r0.y >> sh) & 255u]), xhi, a0);
            a1 = __dp4a(int32_t(s_poly[(r1.y >> sh) & 255u]), xhi, a1);
        }
        s0 = a0; s1 = a1;
    } else if constexpr (K_BITS == 102u) {
        uint32_t p0[4], p1[4];
        load_c2g_g8(blk0, g, p0[0], p0[1], p0[2], p0[3]);
        load_c2g_g8(blk1, g, p1[0], p1[1], p1[2], p1[3]);
        int32_t a0 = 0, a1 = 0;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            int32_t x0 = xb[k * 2u], x1 = xb[k * 2u + 1u];
            uint32_t w00, w01, w10, w11;
            decode_c2g_pair_smem(p0[k], s_poly, w00, w01);
            decode_c2g_pair_smem(p1[k], s_poly, w10, w11);
            a0 = __dp4a(static_cast<int32_t>(w00), x0, a0);
            a0 = __dp4a(static_cast<int32_t>(w01), x1, a0);
            a1 = __dp4a(static_cast<int32_t>(w10), x0, a1);
            a1 = __dp4a(static_cast<int32_t>(w11), x1, a1);
        }
        s0 = a0; s1 = a1;
    } else if constexpr (K_BITS == 103u) {
        uint32_t p0[4], p1[4];
        load_c3g_g8(blk0, g, p0[0], p0[1], p0[2], p0[3]);
        load_c3g_g8(blk1, g, p1[0], p1[1], p1[2], p1[3]);
        int32_t a0 = 0, a1 = 0;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            int32_t x0 = xb[k * 2u], x1 = xb[k * 2u + 1u];
            uint32_t w00, w01, w10, w11;
            decode_c3g_pair_base_smem(p0[k], s_poly, w00, w01);
            decode_c3g_pair_base_smem(p1[k], s_poly, w10, w11);
            a0 = __dp4a(static_cast<int32_t>(w00), x0, a0);
            a0 = __dp4a(static_cast<int32_t>(w01), x1, a0);
            a1 = __dp4a(static_cast<int32_t>(w10), x0, a1);
            a1 = __dp4a(static_cast<int32_t>(w11), x1, a1);
        }
        s0 = a0; s1 = a1;
    } else if constexpr (K_BITS == 2u) {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t tw0 = uint32_t(blk0[64u + g]);
        uint32_t tw1 = uint32_t(blk1[64u + g]);
        const uint2* p0 = reinterpret_cast<const uint2*>(blk0 + pair * 16u);
        const uint2* p1 = reinterpret_cast<const uint2*>(blk1 + pair * 16u);
        uint2 a0 = p0[0], a1 = p0[1], b0v = p1[0], b1v = p1[1];
        uint32_t ra_arr[4] = { a0.x, a0.y, a1.x, a1.y };
        uint32_t rb_arr[4] = { b0v.x, b0v.y, b1v.x, b1v.y };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t ra = ra_arr[c], rb = rb_arr[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((ra >> sh0) & 0x03030303u, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((rb >> sh0) & 0x03030303u, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((ra >> sh1) & 0x03030303u, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((rb >> sh1) & 0x03030303u, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
        }
        s0 = (u0 << 1) - 3 * b0;
        s1 = (u1 << 1) - 3 * b1;
    } else {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[96u + g]);
        uint32_t tw1 = uint32_t(blk1[96u + g]);
        const uint2* p0  = reinterpret_cast<const uint2*>(blk0 + pair * 16u);
        const uint2* p1  = reinterpret_cast<const uint2*>(blk1 + pair * 16u);
        const uint2* hp0 = reinterpret_cast<const uint2*>(blk0 + 64u + h_idx * 16u);
        const uint2* hp1 = reinterpret_cast<const uint2*>(blk1 + 64u + h_idx * 16u);
        uint2 a0 = p0[0], a1 = p0[1], b0v = p1[0], b1v = p1[1];
        uint2 ha0 = hp0[0], ha1 = hp0[1], hb0 = hp1[0], hb1 = hp1[1];
        uint32_t ra_arr[4] = { a0.x, a0.y, a1.x, a1.y };
        uint32_t rb_arr[4] = { b0v.x, b0v.y, b1v.x, b1v.y };
        uint32_t qa_arr[4] = { ha0.x, ha0.y, ha1.x, ha1.y };
        uint32_t qb_arr[4] = { hb0.x, hb0.y, hb1.x, hb1.y };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t ra = ra_arr[c], rb = rb_arr[c];
            uint32_t qa = qa_arr[c], qb = qb_arr[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a(((ra >> sh0) & 0x03030303u) | (((qa >> sh_h0) & 0x01010101u) << 2u), (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a(((rb >> sh0) & 0x03030303u) | (((qb >> sh_h0) & 0x01010101u) << 2u), (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a(((ra >> sh1) & 0x03030303u) | (((qa >> sh_h1) & 0x01010101u) << 2u), (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a(((rb >> sh1) & 0x03030303u) | (((qb >> sh_h1) & 0x01010101u) << 2u), (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
        }
        s0 = (u0 << 1) - 7 * b0;
        s1 = (u1 << 1) - 7 * b1;
    }
}

template <uint32_t K_BITS>
__device__ __forceinline__ void htwist_block_dot4(
    const uint8_t* __restrict__ blk0,
    const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ blk2,
    const uint8_t* __restrict__ blk3,
    const int32_t* __restrict__ xb,
    uint32_t g,
    int32_t& s0, int32_t& s1, int32_t& s2, int32_t& s3,
    const uint32_t* s_poly = nullptr
) {
    int32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    if constexpr (K_BITS == 4u) {
        uint32_t tw0 = uint32_t(blk0[128u + g]);
        uint32_t tw1 = uint32_t(blk1[128u + g]);
        uint32_t tw2 = uint32_t(blk2[128u + g]);
        uint32_t tw3 = uint32_t(blk3[128u + g]);
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + g * 16u);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + g * 16u);
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(blk2 + g * 16u);
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(blk3 + g * 16u);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t r0 = p0[c], r1 = p1[c], r2 = p2[c], r3 = p3[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a(r0 & 0x0F0F0F0Fu, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a(r1 & 0x0F0F0F0Fu, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            accum_dp4a(r2 & 0x0F0F0F0Fu, (tw2 >> c) & 1u, xlo, sum0, sum1, u2, b2);
            accum_dp4a(r3 & 0x0F0F0F0Fu, (tw3 >> c) & 1u, xlo, sum0, sum1, u3, b3);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((r0 >> 4u) & 0x0F0F0F0Fu, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((r1 >> 4u) & 0x0F0F0F0Fu, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
            accum_dp4a((r2 >> 4u) & 0x0F0F0F0Fu, (tw2 >> (c + 4u)) & 1u, xhi, sum0, sum1, u2, b2);
            accum_dp4a((r3 >> 4u) & 0x0F0F0F0Fu, (tw3 >> (c + 4u)) & 1u, xhi, sum0, sum1, u3, b3);
        }
        s0 = (u0 << 1) - 15 * b0; s1 = (u1 << 1) - 15 * b1;
        s2 = (u2 << 1) - 15 * b2; s3 = (u3 << 1) - 15 * b3;
    } else if constexpr (K_BITS == 5u) {
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[160u + g]);
        uint32_t tw1 = uint32_t(blk1[160u + g]);
        uint32_t tw2 = uint32_t(blk2[160u + g]);
        uint32_t tw3 = uint32_t(blk3[160u + g]);
        const uint32_t* p0  = reinterpret_cast<const uint32_t*>(blk0 + g * 16u);
        const uint32_t* p1  = reinterpret_cast<const uint32_t*>(blk1 + g * 16u);
        const uint32_t* p2  = reinterpret_cast<const uint32_t*>(blk2 + g * 16u);
        const uint32_t* p3  = reinterpret_cast<const uint32_t*>(blk3 + g * 16u);
        const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(blk0 + 128u + h_idx * 16u);
        const uint32_t* hp1 = reinterpret_cast<const uint32_t*>(blk1 + 128u + h_idx * 16u);
        const uint32_t* hp2 = reinterpret_cast<const uint32_t*>(blk2 + 128u + h_idx * 16u);
        const uint32_t* hp3 = reinterpret_cast<const uint32_t*>(blk3 + 128u + h_idx * 16u);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t r0 = p0[c],  r1 = p1[c],  r2 = p2[c],  r3 = p3[c];
            uint32_t q0 = hp0[c], q1 = hp1[c], q2 = hp2[c], q3 = hp3[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((r0 & 0x0F0F0F0Fu) | (((q0 >> sh_h0) & 0x01010101u) << 4u), (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((r1 & 0x0F0F0F0Fu) | (((q1 >> sh_h0) & 0x01010101u) << 4u), (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            accum_dp4a((r2 & 0x0F0F0F0Fu) | (((q2 >> sh_h0) & 0x01010101u) << 4u), (tw2 >> c) & 1u, xlo, sum0, sum1, u2, b2);
            accum_dp4a((r3 & 0x0F0F0F0Fu) | (((q3 >> sh_h0) & 0x01010101u) << 4u), (tw3 >> c) & 1u, xlo, sum0, sum1, u3, b3);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a(((r0 >> 4u) & 0x0F0F0F0Fu) | (((q0 >> sh_h1) & 0x01010101u) << 4u), (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a(((r1 >> 4u) & 0x0F0F0F0Fu) | (((q1 >> sh_h1) & 0x01010101u) << 4u), (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
            accum_dp4a(((r2 >> 4u) & 0x0F0F0F0Fu) | (((q2 >> sh_h1) & 0x01010101u) << 4u), (tw2 >> (c + 4u)) & 1u, xhi, sum0, sum1, u2, b2);
            accum_dp4a(((r3 >> 4u) & 0x0F0F0F0Fu) | (((q3 >> sh_h1) & 0x01010101u) << 4u), (tw3 >> (c + 4u)) & 1u, xhi, sum0, sum1, u3, b3);
        }
        s0 = (u0 << 1) - 31 * b0; s1 = (u1 << 1) - 31 * b1;
        s2 = (u2 << 1) - 31 * b2; s3 = (u3 << 1) - 31 * b3;
    } else if constexpr (K_BITS == 1u) {
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[32u + g]);
        uint32_t tw1 = uint32_t(blk1[32u + g]);
        uint32_t tw2 = uint32_t(blk2[32u + g]);
        uint32_t tw3 = uint32_t(blk3[32u + g]);
        const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(blk0 + h_idx * 16u);
        const uint32_t* hp1 = reinterpret_cast<const uint32_t*>(blk1 + h_idx * 16u);
        const uint32_t* hp2 = reinterpret_cast<const uint32_t*>(blk2 + h_idx * 16u);
        const uint32_t* hp3 = reinterpret_cast<const uint32_t*>(blk3 + h_idx * 16u);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t q0 = hp0[c], q1 = hp1[c], q2 = hp2[c], q3 = hp3[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((q0 >> sh_h0) & 0x01010101u, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((q1 >> sh_h0) & 0x01010101u, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            accum_dp4a((q2 >> sh_h0) & 0x01010101u, (tw2 >> c) & 1u, xlo, sum0, sum1, u2, b2);
            accum_dp4a((q3 >> sh_h0) & 0x01010101u, (tw3 >> c) & 1u, xlo, sum0, sum1, u3, b3);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((q0 >> sh_h1) & 0x01010101u, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((q1 >> sh_h1) & 0x01010101u, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
            accum_dp4a((q2 >> sh_h1) & 0x01010101u, (tw2 >> (c + 4u)) & 1u, xhi, sum0, sum1, u2, b2);
            accum_dp4a((q3 >> sh_h1) & 0x01010101u, (tw3 >> (c + 4u)) & 1u, xhi, sum0, sum1, u3, b3);
        }
        s0 = (u0 << 1) - b0; s1 = (u1 << 1) - b1;
        s2 = (u2 << 1) - b2; s3 = (u3 << 1) - b3;
    } else if constexpr (K_BITS == 24u) {
        uint32_t w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
        load_f24_g8(blk0, g, w0_lo, w0_hi);
        load_f24_g8(blk1, g, w1_lo, w1_hi);
        load_f24_g8(blk2, g, w2_lo, w2_hi);
        load_f24_g8(blk3, g, w3_lo, w3_hi);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sh = c * 6u;
            int32_t xlo = xb[c], xhi = xb[c + 4u];
            a0 = __dp4a(int32_t(s_poly[(w0_lo >> sh) & 63u]), xlo, a0);
            a1 = __dp4a(int32_t(s_poly[(w1_lo >> sh) & 63u]), xlo, a1);
            a2 = __dp4a(int32_t(s_poly[(w2_lo >> sh) & 63u]), xlo, a2);
            a3 = __dp4a(int32_t(s_poly[(w3_lo >> sh) & 63u]), xlo, a3);
            a0 = __dp4a(int32_t(s_poly[(w0_hi >> sh) & 63u]), xhi, a0);
            a1 = __dp4a(int32_t(s_poly[(w1_hi >> sh) & 63u]), xhi, a1);
            a2 = __dp4a(int32_t(s_poly[(w2_hi >> sh) & 63u]), xhi, a2);
            a3 = __dp4a(int32_t(s_poly[(w3_hi >> sh) & 63u]), xhi, a3);
        }
        s0 = a0; s1 = a1; s2 = a2; s3 = a3;
    } else if constexpr (K_BITS == 60u) {
        uint2 r0 = *reinterpret_cast<const uint2*>(blk0 + g * 8u);
        uint2 r1 = *reinterpret_cast<const uint2*>(blk1 + g * 8u);
        uint2 r2 = *reinterpret_cast<const uint2*>(blk2 + g * 8u);
        uint2 r3 = *reinterpret_cast<const uint2*>(blk3 + g * 8u);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sh = c * 8u;
            int32_t xlo = xb[c], xhi = xb[c + 4u];
            a0 = __dp4a(int32_t(s_poly[(r0.x >> sh) & 255u]), xlo, a0);
            a1 = __dp4a(int32_t(s_poly[(r1.x >> sh) & 255u]), xlo, a1);
            a2 = __dp4a(int32_t(s_poly[(r2.x >> sh) & 255u]), xlo, a2);
            a3 = __dp4a(int32_t(s_poly[(r3.x >> sh) & 255u]), xlo, a3);
            a0 = __dp4a(int32_t(s_poly[(r0.y >> sh) & 255u]), xhi, a0);
            a1 = __dp4a(int32_t(s_poly[(r1.y >> sh) & 255u]), xhi, a1);
            a2 = __dp4a(int32_t(s_poly[(r2.y >> sh) & 255u]), xhi, a2);
            a3 = __dp4a(int32_t(s_poly[(r3.y >> sh) & 255u]), xhi, a3);
        }
        s0 = a0; s1 = a1; s2 = a2; s3 = a3;
    } else if constexpr (K_BITS == 102u) {
        uint32_t p0[4], p1[4], p2[4], p3[4];
        load_c2g_g8(blk0, g, p0[0], p0[1], p0[2], p0[3]);
        load_c2g_g8(blk1, g, p1[0], p1[1], p1[2], p1[3]);
        load_c2g_g8(blk2, g, p2[0], p2[1], p2[2], p2[3]);
        load_c2g_g8(blk3, g, p3[0], p3[1], p3[2], p3[3]);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            int32_t x0 = xb[k * 2u], x1 = xb[k * 2u + 1u];
            uint32_t w00, w01, w10, w11, w20, w21, w30, w31;
            decode_c2g_pair_smem(p0[k], s_poly, w00, w01);
            decode_c2g_pair_smem(p1[k], s_poly, w10, w11);
            decode_c2g_pair_smem(p2[k], s_poly, w20, w21);
            decode_c2g_pair_smem(p3[k], s_poly, w30, w31);
            a0 = __dp4a(static_cast<int32_t>(w00), x0, a0);
            a0 = __dp4a(static_cast<int32_t>(w01), x1, a0);
            a1 = __dp4a(static_cast<int32_t>(w10), x0, a1);
            a1 = __dp4a(static_cast<int32_t>(w11), x1, a1);
            a2 = __dp4a(static_cast<int32_t>(w20), x0, a2);
            a2 = __dp4a(static_cast<int32_t>(w21), x1, a2);
            a3 = __dp4a(static_cast<int32_t>(w30), x0, a3);
            a3 = __dp4a(static_cast<int32_t>(w31), x1, a3);
        }
        s0 = a0; s1 = a1; s2 = a2; s3 = a3;
    } else if constexpr (K_BITS == 103u) {
        uint32_t p0[4], p1[4], p2[4], p3[4];
        load_c3g_g8(blk0, g, p0[0], p0[1], p0[2], p0[3]);
        load_c3g_g8(blk1, g, p1[0], p1[1], p1[2], p1[3]);
        load_c3g_g8(blk2, g, p2[0], p2[1], p2[2], p2[3]);
        load_c3g_g8(blk3, g, p3[0], p3[1], p3[2], p3[3]);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            int32_t x0 = xb[k * 2u], x1 = xb[k * 2u + 1u];
            uint32_t w00, w01, w10, w11, w20, w21, w30, w31;
            decode_c3g_pair_base_smem(p0[k], s_poly, w00, w01);
            decode_c3g_pair_base_smem(p1[k], s_poly, w10, w11);
            decode_c3g_pair_base_smem(p2[k], s_poly, w20, w21);
            decode_c3g_pair_base_smem(p3[k], s_poly, w30, w31);
            a0 = __dp4a(static_cast<int32_t>(w00), x0, a0);
            a0 = __dp4a(static_cast<int32_t>(w01), x1, a0);
            a1 = __dp4a(static_cast<int32_t>(w10), x0, a1);
            a1 = __dp4a(static_cast<int32_t>(w11), x1, a1);
            a2 = __dp4a(static_cast<int32_t>(w20), x0, a2);
            a2 = __dp4a(static_cast<int32_t>(w21), x1, a2);
            a3 = __dp4a(static_cast<int32_t>(w30), x0, a3);
            a3 = __dp4a(static_cast<int32_t>(w31), x1, a3);
        }
        s0 = a0; s1 = a1; s2 = a2; s3 = a3;
    } else if constexpr (K_BITS == 2u) {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t tw0 = uint32_t(blk0[64u + g]);
        uint32_t tw1 = uint32_t(blk1[64u + g]);
        uint32_t tw2 = uint32_t(blk2[64u + g]);
        uint32_t tw3 = uint32_t(blk3[64u + g]);
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + pair * 16u);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + pair * 16u);
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(blk2 + pair * 16u);
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(blk3 + pair * 16u);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t r0 = p0[c], r1 = p1[c], r2 = p2[c], r3 = p3[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a((r0 >> sh0) & 0x03030303u, (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a((r1 >> sh0) & 0x03030303u, (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            accum_dp4a((r2 >> sh0) & 0x03030303u, (tw2 >> c) & 1u, xlo, sum0, sum1, u2, b2);
            accum_dp4a((r3 >> sh0) & 0x03030303u, (tw3 >> c) & 1u, xlo, sum0, sum1, u3, b3);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a((r0 >> sh1) & 0x03030303u, (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a((r1 >> sh1) & 0x03030303u, (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
            accum_dp4a((r2 >> sh1) & 0x03030303u, (tw2 >> (c + 4u)) & 1u, xhi, sum0, sum1, u2, b2);
            accum_dp4a((r3 >> sh1) & 0x03030303u, (tw3 >> (c + 4u)) & 1u, xhi, sum0, sum1, u3, b3);
        }
        s0 = (u0 << 1) - 3 * b0; s1 = (u1 << 1) - 3 * b1;
        s2 = (u2 << 1) - 3 * b2; s3 = (u3 << 1) - 3 * b3;
    } else {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t h_idx = g >> 2;
        uint32_t sh_h0 = (g & 3u) * 2u;
        uint32_t sh_h1 = sh_h0 + 1u;
        uint32_t tw0 = uint32_t(blk0[96u + g]);
        uint32_t tw1 = uint32_t(blk1[96u + g]);
        uint32_t tw2 = uint32_t(blk2[96u + g]);
        uint32_t tw3 = uint32_t(blk3[96u + g]);
        const uint32_t* p0  = reinterpret_cast<const uint32_t*>(blk0 + pair * 16u);
        const uint32_t* p1  = reinterpret_cast<const uint32_t*>(blk1 + pair * 16u);
        const uint32_t* p2  = reinterpret_cast<const uint32_t*>(blk2 + pair * 16u);
        const uint32_t* p3  = reinterpret_cast<const uint32_t*>(blk3 + pair * 16u);
        const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(blk0 + 64u + h_idx * 16u);
        const uint32_t* hp1 = reinterpret_cast<const uint32_t*>(blk1 + 64u + h_idx * 16u);
        const uint32_t* hp2 = reinterpret_cast<const uint32_t*>(blk2 + 64u + h_idx * 16u);
        const uint32_t* hp3 = reinterpret_cast<const uint32_t*>(blk3 + 64u + h_idx * 16u);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t r0 = p0[c],  r1 = p1[c],  r2 = p2[c],  r3 = p3[c];
            uint32_t q0 = hp0[c], q1 = hp1[c], q2 = hp2[c], q3 = hp3[c];
            int32_t xlo = xb[c], sum0, sum1;
            make_x_dp4a(xlo, sum0, sum1);
            accum_dp4a(((r0 >> sh0) & 0x03030303u) | (((q0 >> sh_h0) & 0x01010101u) << 2u), (tw0 >> c) & 1u, xlo, sum0, sum1, u0, b0);
            accum_dp4a(((r1 >> sh0) & 0x03030303u) | (((q1 >> sh_h0) & 0x01010101u) << 2u), (tw1 >> c) & 1u, xlo, sum0, sum1, u1, b1);
            accum_dp4a(((r2 >> sh0) & 0x03030303u) | (((q2 >> sh_h0) & 0x01010101u) << 2u), (tw2 >> c) & 1u, xlo, sum0, sum1, u2, b2);
            accum_dp4a(((r3 >> sh0) & 0x03030303u) | (((q3 >> sh_h0) & 0x01010101u) << 2u), (tw3 >> c) & 1u, xlo, sum0, sum1, u3, b3);
            int32_t xhi = xb[c + 4u];
            make_x_dp4a(xhi, sum0, sum1);
            accum_dp4a(((r0 >> sh1) & 0x03030303u) | (((q0 >> sh_h1) & 0x01010101u) << 2u), (tw0 >> (c + 4u)) & 1u, xhi, sum0, sum1, u0, b0);
            accum_dp4a(((r1 >> sh1) & 0x03030303u) | (((q1 >> sh_h1) & 0x01010101u) << 2u), (tw1 >> (c + 4u)) & 1u, xhi, sum0, sum1, u1, b1);
            accum_dp4a(((r2 >> sh1) & 0x03030303u) | (((q2 >> sh_h1) & 0x01010101u) << 2u), (tw2 >> (c + 4u)) & 1u, xhi, sum0, sum1, u2, b2);
            accum_dp4a(((r3 >> sh1) & 0x03030303u) | (((q3 >> sh_h1) & 0x01010101u) << 2u), (tw3 >> (c + 4u)) & 1u, xhi, sum0, sum1, u3, b3);
        }
        s0 = (u0 << 1) - 7 * b0; s1 = (u1 << 1) - 7 * b1;
        s2 = (u2 << 1) - 7 * b2; s3 = (u3 << 1) - 7 * b3;
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_dot_grouped_matvec(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    HTwistMatvecParams p
) {
    __shared__ DecodePolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(threadIdx.x, 64u);
        __syncthreads();
    }
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t row0  = blockIdx.x * 4u + sg_id * 2u; // 2 warps/block * 2 rows/warp = 4 rows/block
    if (row0 >= p.rows) return;
    const uint32_t row1 = row0 + 1u;
    const bool has_row1 = (row1 < p.rows);

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint8_t* row0_ptr = data + size_t(row0) * nb * stride;
    const uint8_t* row1_ptr = has_row1 ? (row0_ptr + size_t(nb) * stride) : row0_ptr;
    const __half*  sc_row0  = w_scales + size_t(row0) * ng;
    const __half*  sc_row1  = has_row1 ? (sc_row0 + ng) : sc_row0;

    const uint32_t sb_off = lane >> 3; // 0..3
    const uint32_t g      = lane & 7u; // 0..7
    const uint32_t n_splits = gridDim.y;
    const uint32_t split_id = blockIdx.y;
    const uint32_t b_per    = (nb + n_splits - 1u) / n_splits;
    const uint32_t b_start  = split_id * b_per;
    const uint32_t b_end    = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    if (b_start >= b_end) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = b_start + sb_off; b < b_end; b += 4u) {
        uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        if (g_idx >= ng) continue;
        const uint8_t* blk0 = row0_ptr + size_t(b) * stride;
        const uint8_t* blk1 = row1_ptr + size_t(b) * stride;
        const int32_t* xb   = x4 + (b * 64u + g * 8u);

        int32_t s0, s1;
        htwist_block_dot2<K_BITS>(blk0, blk1, xb, g, s0, s1, s_poly.ptr());

        float x_sc = x_scales[g_idx];
        acc0 = fmaf(float(s0), __half2float(sc_row0[g_idx]) * x_sc, acc0);
        acc1 = fmaf(float(s1), __half2float(sc_row1[g_idx]) * x_sc, acc1);
    }

    float tot0 = warp_sum(acc0);
    float tot1 = warp_sum(acc1);
    if (lane == 0u) {
        if (n_splits > 1u) {
            atomicAdd(&out[row0], tot0);
            if (has_row1) atomicAdd(&out[row1], tot1);
        } else if (p.add_residual != 0u) {
            out[row0] += tot0;
            if (has_row1) out[row1] += tot1;
        } else {
            out[row0] = tot0;
            if (has_row1) out[row1] = tot1;
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_qkv_matvec(
    const uint8_t* __restrict__ q_data, const __half* __restrict__ q_scales, const float* __restrict__ q_bias, float* __restrict__ q_out,
    const uint8_t* __restrict__ k_data, const __half* __restrict__ k_scales, const float* __restrict__ k_bias, float* __restrict__ k_out,
    const uint8_t* __restrict__ v_data, const __half* __restrict__ v_scales, const float* __restrict__ v_bias, float* __restrict__ v_out,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    HTwistQkvParams p
) {
    __shared__ DecodePolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(threadIdx.x, blockDim.x);
        __syncthreads();
    }
    const uint32_t sg_id  = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t bx     = blockIdx.x;
    const bool     split2 = (blockDim.x == 128u);
    const uint32_t rpair  = split2 ? (sg_id >> 1) : sg_id; // 0..1 -> 2 rows/pair = 4 rows/block
    const uint32_t khalf  = split2 ? (sg_id & 1u) : 0u;

    const uint8_t* data;
    const __half*  w_scales;
    const float*   bias;
    float*         out;
    uint32_t       rows;
    uint32_t       local_bx;

    if (bx < p.q_tgs) {
        data = q_data; w_scales = q_scales; bias = q_bias; out = q_out; rows = p.q_rows; local_bx = bx;
    } else if (bx < p.q_tgs + p.k_tgs) {
        data = k_data; w_scales = k_scales; bias = k_bias; out = k_out; rows = p.k_rows; local_bx = bx - p.q_tgs;
    } else {
        data = v_data; w_scales = v_scales; bias = v_bias; out = v_out; rows = p.v_rows; local_bx = bx - p.q_tgs - p.k_tgs;
    }

    const uint32_t row0 = local_bx * 4u + rpair * 2u;
    if (row0 >= rows) return;
    const uint32_t row1 = row0 + 1u;
    const bool has_row1 = (row1 < rows);

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint8_t* row0_ptr = data + size_t(row0) * nb * stride;
    const uint8_t* row1_ptr = has_row1 ? (row0_ptr + size_t(nb) * stride) : row0_ptr;
    const __half*  sc_row0  = w_scales + size_t(row0) * ng;
    const __half*  sc_row1  = has_row1 ? (sc_row0 + ng) : sc_row0;

    const uint32_t sb_off  = lane >> 3;
    const uint32_t g       = lane & 7u;
    const uint32_t b_mid   = split2 ? (nb >> 1) : nb;
    const uint32_t b_start = khalf ? b_mid : 0u;
    const uint32_t b_end   = khalf ? nb : b_mid;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = b_start + sb_off; b < b_end; b += 4u) {
        uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        if (g_idx >= ng) continue;
        const uint8_t* blk0 = row0_ptr + size_t(b) * stride;
        const uint8_t* blk1 = row1_ptr + size_t(b) * stride;
        const int32_t* xb   = x4 + (b * 64u + g * 8u);
        int32_t s0, s1;
        htwist_block_dot2<K_BITS>(blk0, blk1, xb, g, s0, s1, s_poly.ptr());
        float x_sc = x_scales[g_idx];
        acc0 = fmaf(float(s0), __half2float(sc_row0[g_idx]) * x_sc, acc0);
        acc1 = fmaf(float(s1), __half2float(sc_row1[g_idx]) * x_sc, acc1);
    }

    float tot0 = warp_sum(acc0);
    float tot1 = warp_sum(acc1);
    if (split2) {
        __shared__ float s_part[2][2];
        if (khalf == 1u && lane == 0u) {
            s_part[rpair][0] = tot0;
            s_part[rpair][1] = tot1;
        }
        __syncthreads();
        if (khalf == 0u && lane == 0u) {
            tot0 += s_part[rpair][0];
            tot1 += s_part[rpair][1];
            if (bias) {
                out[row0] = tot0 + bias[row0];
                if (has_row1) out[row1] = tot1 + bias[row1];
            } else {
                out[row0] = tot0;
                if (has_row1) out[row1] = tot1;
            }
        }
    } else if (lane == 0u) {
        if (bias) {
            out[row0] = tot0 + bias[row0];
            if (has_row1) out[row1] = tot1 + bias[row1];
        } else {
            out[row0] = tot0;
            if (has_row1) out[row1] = tot1;
        }
    }
}

// =============================================================================
// 3. INT8 Tensor Core (`mma.sync.aligned.m16n8k32`) Helpers & Dense/Attn Prefill
// =============================================================================

__device__ __forceinline__ uint32_t unpack_q_i8x4(uint32_t u_packed, uint32_t max_odd, uint32_t tw) {
    uint32_t u2 = u_packed << 1u;
    uint32_t ev = u2 & 0x00FF00FFu;
    uint32_t od = (u2 >> 8u) & 0x00FF00FFu;
    uint32_t m_pair  = max_odd * 0x00010001u;
    uint32_t m2_pair = m_pair << 1u;
    uint32_t lo = tw ? (0x01000100u + od - ev) : (0x01000100u + ev - m_pair);
    uint32_t hi = tw ? (0x01000100u + m2_pair - ev - od) : (0x01000100u + od - m_pair);
    return (lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8u);
}

// Cooperative 256-thread unpack of 64 rows x 128 cols (1 half-superblock `gh` in {0,1})
// straight into s_W[64][36] (uint32_t = 4x int8).
// Each thread handles 1 row (`wr = tid >> 2`) and 1 of 4 32-bit lanes (`wc4 = tid & 3`).
// Eliminates duplicate `raw`/`qh`/`tw` loads AND eliminates duplicate unpack across warps!
struct RegW128 {
    uint32_t r0, r1, r2, r3, qh, tw4;
};

template <uint32_t K_BITS>
__device__ __forceinline__ void prefetch_w128_regs(
    const uint8_t* __restrict__ data,
    size_t row_bytes,
    uint32_t r_base,
    uint32_t rows_lim,
    uint32_t b,
    uint32_t stride,
    uint32_t gh,
    uint32_t tid,
    RegW128& rw
) {
    const uint32_t wr  = tid >> 2;
    const uint32_t wc4 = tid & 3u;
    const uint32_t row = r_base + wr;
    if (row >= rows_lim) {
        rw.r0 = 0u; rw.r1 = 0u; rw.r2 = 0u; rw.r3 = 0u; rw.qh = 0u; rw.tw4 = 0u;
        return;
    }
    const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
    if constexpr (K_BITS == 4u) {
        rw.tw4 = *reinterpret_cast<const uint32_t*>(blk + 128u + gh * 4u);
        rw.r0  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 0u) * 16u + wc4 * 4u);
        rw.r1  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 1u) * 16u + wc4 * 4u);
        rw.r2  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 2u) * 16u + wc4 * 4u);
        rw.r3  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 3u) * 16u + wc4 * 4u);
    } else if constexpr (K_BITS == 5u) {
        rw.qh  = *reinterpret_cast<const uint32_t*>(blk + 128u + gh * 16u + wc4 * 4u);
        rw.tw4 = *reinterpret_cast<const uint32_t*>(blk + 160u + gh * 4u);
        rw.r0  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 0u) * 16u + wc4 * 4u);
        rw.r1  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 1u) * 16u + wc4 * 4u);
        rw.r2  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 2u) * 16u + wc4 * 4u);
        rw.r3  = *reinterpret_cast<const uint32_t*>(blk + (gh * 4u + 3u) * 16u + wc4 * 4u);
    } else if constexpr (K_BITS == 1u) {
        rw.qh  = *reinterpret_cast<const uint32_t*>(blk + gh * 16u + wc4 * 4u);
        rw.tw4 = *reinterpret_cast<const uint32_t*>(blk + 32u + gh * 4u);
    } else if constexpr (K_BITS == 24u) {
        if (wc4 < 3u) {
            uint2 v = *reinterpret_cast<const uint2*>(blk + gh * 24u + wc4 * 8u);
            rw.r0 = v.x; rw.r1 = v.y;
        } else {
            rw.r0 = 0u; rw.r1 = 0u;
        }
    } else if constexpr (K_BITS == 60u) {
        uint2 v = *reinterpret_cast<const uint2*>(blk + gh * 32u + wc4 * 8u);
        rw.r0 = v.x; rw.r1 = v.y;
    } else if constexpr (K_BITS == 102u) {
        const uint32_t g = gh * 4u + wc4;
        const uint32_t base = (g >> 1u) * 20u + ((g & 1u) ? 8u : 0u);
        rw.r0 = *reinterpret_cast<const uint32_t*>(blk + base);
        rw.r1 = *reinterpret_cast<const uint32_t*>(blk + base + 4u);
        rw.r2 = *reinterpret_cast<const uint32_t*>(blk + base + 8u);
    } else if constexpr (K_BITS == 103u) {
        const uint32_t base = (gh * 4u + wc4) * 12u;
        rw.r0 = *reinterpret_cast<const uint32_t*>(blk + base);
        rw.r1 = *reinterpret_cast<const uint32_t*>(blk + base + 4u);
        rw.r2 = *reinterpret_cast<const uint32_t*>(blk + base + 8u);
    } else if constexpr (K_BITS == 3u) {
        rw.r0  = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 0u) * 16u + wc4 * 4u);
        rw.r1  = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 1u) * 16u + wc4 * 4u);
        rw.qh  = *reinterpret_cast<const uint32_t*>(blk + 64u + gh * 16u + wc4 * 4u);
        rw.tw4 = *reinterpret_cast<const uint32_t*>(blk + 96u + gh * 4u);
    } else {
        rw.r0  = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 0u) * 16u + wc4 * 4u);
        rw.r1  = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 1u) * 16u + wc4 * 4u);
        rw.tw4 = *reinterpret_cast<const uint32_t*>(blk + 64u + gh * 4u);
    }
}

template <uint32_t K_BITS>
__device__ __forceinline__ void unpack_w128_regs_to_smem(
    const RegW128& rw,
    uint32_t r_base,
    uint32_t rows_lim,
    uint32_t tid,
    uint32_t (&s_W)[64][36],
    uint32_t f24_reg = 0u,
    const uint32_t* s_f600 = nullptr
) {
    const uint32_t wr  = tid >> 2;
    const uint32_t wc4 = tid & 3u;
    const bool row_ok  = (r_base + wr < rows_lim);
    if constexpr (K_BITS == 24u) {
        const uint32_t quad_base = (tid & 31u) & ~3u;
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, rw.r0, quad_base + 0u);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, rw.r1, quad_base + 0u);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, rw.r0, quad_base + 1u);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, rw.r1, quad_base + 1u);
        uint32_t w4 = __shfl_sync(0xFFFFFFFFu, rw.r0, quad_base + 2u);
        uint32_t w5 = __shfl_sync(0xFFFFFFFFu, rw.r1, quad_base + 2u);
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        uint32_t lo24, hi24;
        if (wc4 == 0u)      { lo24 = w0;                        hi24 = (w0 >> 24u) | (w1 << 8u); }
        else if (wc4 == 1u) { lo24 = (w1 >> 16u) | (w2 << 16u); hi24 = (w2 >> 8u); }
        else if (wc4 == 2u) { lo24 = w3;                        hi24 = (w3 >> 24u) | (w4 << 8u); }
        else                { lo24 = (w4 >> 16u) | (w5 << 16u); hi24 = (w5 >> 8u); }
        uint4 out_lo = make_uint4(
            s_f600[lo24 & 63u],
            s_f600[(lo24 >> 6u) & 63u],
            s_f600[(lo24 >> 12u) & 63u],
            s_f600[(lo24 >> 18u) & 63u]
        );
        uint4 out_hi = make_uint4(
            s_f600[hi24 & 63u],
            s_f600[(hi24 >> 6u) & 63u],
            s_f600[(hi24 >> 12u) & 63u],
            s_f600[(hi24 >> 18u) & 63u]
        );
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = out_lo;
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = out_hi;
        return;
    } else if constexpr (K_BITS == 60u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        uint4 out_lo = make_uint4(
            s_f600[rw.r0 & 255u],
            s_f600[(rw.r0 >> 8u) & 255u],
            s_f600[(rw.r0 >> 16u) & 255u],
            s_f600[rw.r0 >> 24u]
        );
        uint4 out_hi = make_uint4(
            s_f600[rw.r1 & 255u],
            s_f600[(rw.r1 >> 8u) & 255u],
            s_f600[(rw.r1 >> 16u) & 255u],
            s_f600[rw.r1 >> 24u]
        );
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = out_lo;
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = out_hi;
        return;
    } else if constexpr (K_BITS == 102u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        uint32_t p0, p1, p2, p3;
        unpack_c2g_u3(rw.r0, rw.r1, rw.r2, (wc4 & 1u) != 0u, p0, p1, p2, p3);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        decode_c2g_pair_base_smem(p0, s_f600, w0, w1);
        decode_c2g_pair_base_smem(p1, s_f600, w2, w3);
        decode_c2g_pair_base_smem(p2, s_f600, w4, w5);
        decode_c2g_pair_base_smem(p3, s_f600, w6, w7);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(w0, w1, w2, w3);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(w4, w5, w6, w7);
        return;
    } else if constexpr (K_BITS == 103u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        uint32_t p0, p1, p2, p3;
        unpack_c3g_u3(rw.r0, rw.r1, rw.r2, p0, p1, p2, p3);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        decode_c3g_pair_ht_smem(p0, s_f600, w0, w1);
        decode_c3g_pair_ht_smem(p1, s_f600, w2, w3);
        decode_c3g_pair_ht_smem(p2, s_f600, w4, w5);
        decode_c3g_pair_ht_smem(p3, s_f600, w6, w7);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(w0, w1, w2, w3);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(w4, w5, w6, w7);
        return;
    }
    if (!row_ok) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            s_W[wr][sub * 8u + wc4]      = 0u;
            s_W[wr][sub * 8u + 4u + wc4] = 0u;
        }
        return;
    }
    if constexpr (K_BITS == 4u) {
        uint32_t raws[4] = { rw.r0, rw.r1, rw.r2, rw.r3 };
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t tw8 = (rw.tw4 >> (sub * 8u)) & 0xFFu;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4(raws[sub] & 0x0F0F0F0Fu, 15u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4((raws[sub] >> 4u) & 0x0F0F0F0Fu, 15u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 5u) {
        uint32_t raws[4] = { rw.r0, rw.r1, rw.r2, rw.r3 };
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t tw8 = (rw.tw4 >> (sub * 8u)) & 0xFFu;
            uint32_t p0 = sub * 2u;
            uint32_t p1 = p0 + 1u;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4((raws[sub] & 0x0F0F0F0Fu) | (((rw.qh >> p0) & 0x01010101u) << 4u), 31u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4(((raws[sub] >> 4u) & 0x0F0F0F0Fu) | (((rw.qh >> p1) & 0x01010101u) << 4u), 31u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 1u) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t tw8 = (rw.tw4 >> (sub * 8u)) & 0xFFu;
            uint32_t p0 = sub * 2u;
            uint32_t p1 = p0 + 1u;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4((rw.qh >> p0) & 0x01010101u, 1u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4((rw.qh >> p1) & 0x01010101u, 1u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 3u) {
        uint32_t t0 = rw.tw4 & 0xFFu;
        uint32_t t1 = (rw.tw4 >> 8u) & 0xFFu;
        uint32_t t2 = (rw.tw4 >> 16u) & 0xFFu;
        uint32_t t3 = (rw.tw4 >> 24u) & 0xFFu;
        s_W[wr][0u * 8u + wc4]      = unpack_q_i8x4((rw.r0 & 0x03030303u) | ((rw.qh & 0x01010101u) << 2u), 7u, (t0 >> wc4) & 1u);
        s_W[wr][0u * 8u + 4u + wc4] = unpack_q_i8x4(((rw.r0 >> 2u) & 0x03030303u) | (((rw.qh >> 1u) & 0x01010101u) << 2u), 7u, (t0 >> (wc4 + 4u)) & 1u);
        s_W[wr][1u * 8u + wc4]      = unpack_q_i8x4(((rw.r0 >> 4u) & 0x03030303u) | (((rw.qh >> 2u) & 0x01010101u) << 2u), 7u, (t1 >> wc4) & 1u);
        s_W[wr][1u * 8u + 4u + wc4] = unpack_q_i8x4(((rw.r0 >> 6u) & 0x03030303u) | (((rw.qh >> 3u) & 0x01010101u) << 2u), 7u, (t1 >> (wc4 + 4u)) & 1u);
        s_W[wr][2u * 8u + wc4]      = unpack_q_i8x4((rw.r1 & 0x03030303u) | (((rw.qh >> 4u) & 0x01010101u) << 2u), 7u, (t2 >> wc4) & 1u);
        s_W[wr][2u * 8u + 4u + wc4] = unpack_q_i8x4(((rw.r1 >> 2u) & 0x03030303u) | (((rw.qh >> 5u) & 0x01010101u) << 2u), 7u, (t2 >> (wc4 + 4u)) & 1u);
        s_W[wr][3u * 8u + wc4]      = unpack_q_i8x4(((rw.r1 >> 4u) & 0x03030303u) | (((rw.qh >> 6u) & 0x01010101u) << 2u), 7u, (t3 >> wc4) & 1u);
        s_W[wr][3u * 8u + 4u + wc4] = unpack_q_i8x4(((rw.r1 >> 6u) & 0x03030303u) | (((rw.qh >> 7u) & 0x01010101u) << 2u), 7u, (t3 >> (wc4 + 4u)) & 1u);
    } else {
        uint32_t t0 = rw.tw4 & 0xFFu;
        uint32_t t1 = (rw.tw4 >> 8u) & 0xFFu;
        uint32_t t2 = (rw.tw4 >> 16u) & 0xFFu;
        uint32_t t3 = (rw.tw4 >> 24u) & 0xFFu;
        s_W[wr][0u * 8u + wc4]      = unpack_q_i8x4(rw.r0 & 0x03030303u, 3u, (t0 >> wc4) & 1u);
        s_W[wr][0u * 8u + 4u + wc4] = unpack_q_i8x4((rw.r0 >> 2u) & 0x03030303u, 3u, (t0 >> (wc4 + 4u)) & 1u);
        s_W[wr][1u * 8u + wc4]      = unpack_q_i8x4((rw.r0 >> 4u) & 0x03030303u, 3u, (t1 >> wc4) & 1u);
        s_W[wr][1u * 8u + 4u + wc4] = unpack_q_i8x4((rw.r0 >> 6u) & 0x03030303u, 3u, (t1 >> (wc4 + 4u)) & 1u);
        s_W[wr][2u * 8u + wc4]      = unpack_q_i8x4(rw.r1 & 0x03030303u, 3u, (t2 >> wc4) & 1u);
        s_W[wr][2u * 8u + 4u + wc4] = unpack_q_i8x4((rw.r1 >> 2u) & 0x03030303u, 3u, (t2 >> (wc4 + 4u)) & 1u);
        s_W[wr][3u * 8u + wc4]      = unpack_q_i8x4((rw.r1 >> 4u) & 0x03030303u, 3u, (t3 >> wc4) & 1u);
        s_W[wr][3u * 8u + 4u + wc4] = unpack_q_i8x4((rw.r1 >> 6u) & 0x03030303u, 3u, (t3 >> (wc4 + 4u)) & 1u);
    }
}

template <uint32_t K_BITS>
__device__ __forceinline__ void coop_unpack_w128_to_smem(
    const uint8_t* __restrict__ data,
    size_t row_bytes,
    uint32_t r_base,
    uint32_t rows_lim,
    uint32_t b,
    uint32_t stride,
    uint32_t gh,
    uint32_t tid,
    uint32_t (&s_W)[64][36],
    uint32_t f24_reg = 0u,
    const uint32_t* s_f600 = nullptr
) {
    const uint32_t wr  = tid >> 2;  // 0..63
    const uint32_t wc4 = tid & 3u;  // 0..3
    const uint32_t row = r_base + wr;
    const bool row_ok  = (row < rows_lim);
    if constexpr (K_BITS == 24u) {
        uint2 v = make_uint2(0u, 0u);
        if (row_ok && wc4 < 3u) {
            const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
            v = *reinterpret_cast<const uint2*>(blk + gh * 24u + wc4 * 8u);
        }
        const uint32_t quad_base = (tid & 31u) & ~3u;
        uint32_t w0 = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 0u);
        uint32_t w1 = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 0u);
        uint32_t w2 = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 1u);
        uint32_t w3 = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 1u);
        uint32_t w4 = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 2u);
        uint32_t w5 = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 2u);
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        uint32_t lo24, hi24;
        if (wc4 == 0u)      { lo24 = w0;                        hi24 = (w0 >> 24u) | (w1 << 8u); }
        else if (wc4 == 1u) { lo24 = (w1 >> 16u) | (w2 << 16u); hi24 = (w2 >> 8u); }
        else if (wc4 == 2u) { lo24 = w3;                        hi24 = (w3 >> 24u) | (w4 << 8u); }
        else                { lo24 = (w4 >> 16u) | (w5 << 16u); hi24 = (w5 >> 8u); }
        uint4 out_lo = make_uint4(
            s_f600[lo24 & 63u],
            s_f600[(lo24 >> 6u) & 63u],
            s_f600[(lo24 >> 12u) & 63u],
            s_f600[(lo24 >> 18u) & 63u]
        );
        uint4 out_hi = make_uint4(
            s_f600[hi24 & 63u],
            s_f600[(hi24 >> 6u) & 63u],
            s_f600[(hi24 >> 12u) & 63u],
            s_f600[(hi24 >> 18u) & 63u]
        );
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = out_lo;
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = out_hi;
        return;
    } else if constexpr (K_BITS == 60u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
        // 32 contiguous bytes/half-superblock (32B aligned, block_stride == 64):
        // 1 uint2 (LDG.E.64) per wc4 -> 100% sector efficiency, s_f600 smem LUT, 2x STS.128!
        uint2 v = *reinterpret_cast<const uint2*>(blk + gh * 32u + wc4 * 8u);
        uint4 out_lo = make_uint4(
            s_f600[v.x & 255u],
            s_f600[(v.x >> 8u) & 255u],
            s_f600[(v.x >> 16u) & 255u],
            s_f600[v.x >> 24u]
        );
        uint4 out_hi = make_uint4(
            s_f600[v.y & 255u],
            s_f600[(v.y >> 8u) & 255u],
            s_f600[(v.y >> 16u) & 255u],
            s_f600[v.y >> 24u]
        );
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = out_lo;
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = out_hi;
        return;
    } else if constexpr (K_BITS == 102u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
        uint32_t p0, p1, p2, p3;
        load_c2g_g8(blk, gh * 4u + wc4, p0, p1, p2, p3);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        decode_c2g_pair_base_smem(p0, s_f600, w0, w1);
        decode_c2g_pair_base_smem(p1, s_f600, w2, w3);
        decode_c2g_pair_base_smem(p2, s_f600, w4, w5);
        decode_c2g_pair_base_smem(p3, s_f600, w6, w7);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(w0, w1, w2, w3);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(w4, w5, w6, w7);
        return;
    } else if constexpr (K_BITS == 103u) {
        if (!row_ok) {
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
        uint32_t p0, p1, p2, p3;
        load_c3g_g8(blk, gh * 4u + wc4, p0, p1, p2, p3);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        decode_c3g_pair_ht_smem(p0, s_f600, w0, w1);
        decode_c3g_pair_ht_smem(p1, s_f600, w2, w3);
        decode_c3g_pair_ht_smem(p2, s_f600, w4, w5);
        decode_c3g_pair_ht_smem(p3, s_f600, w6, w7);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u])      = make_uint4(w0, w1, w2, w3);
        *reinterpret_cast<uint4*>(&s_W[wr][wc4 * 8u + 4u]) = make_uint4(w4, w5, w6, w7);
        return;
    }
    if (!row_ok) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            s_W[wr][sub * 8u + wc4]      = 0u;
            s_W[wr][sub * 8u + 4u + wc4] = 0u;
        }
        return;
    }
    const uint8_t* blk = data + size_t(row) * row_bytes + size_t(b) * stride;
    if constexpr (K_BITS == 4u) {
        uint32_t tw4 = *reinterpret_cast<const uint32_t*>(blk + 128u + gh * 4u);
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t g = gh * 4u + sub;
            uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + wc4 * 4u);
            uint32_t tw8 = (tw4 >> (sub * 8u)) & 0xFFu;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4(raw & 0x0F0F0F0Fu, 15u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4((raw >> 4u) & 0x0F0F0F0Fu, 15u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 5u) {
        uint32_t qh  = *reinterpret_cast<const uint32_t*>(blk + 128u + gh * 16u + wc4 * 4u);
        uint32_t tw4 = *reinterpret_cast<const uint32_t*>(blk + 160u + gh * 4u);
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t g = gh * 4u + sub;
            uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + wc4 * 4u);
            uint32_t tw8 = (tw4 >> (sub * 8u)) & 0xFFu;
            uint32_t p0 = sub * 2u;
            uint32_t p1 = p0 + 1u;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4((raw & 0x0F0F0F0Fu) | (((qh >> p0) & 0x01010101u) << 4u), 31u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4(((raw >> 4u) & 0x0F0F0F0Fu) | (((qh >> p1) & 0x01010101u) << 4u), 31u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 1u) {
        uint32_t qh  = *reinterpret_cast<const uint32_t*>(blk + gh * 16u + wc4 * 4u);
        uint32_t tw4 = *reinterpret_cast<const uint32_t*>(blk + 32u + gh * 4u);
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t tw8 = (tw4 >> (sub * 8u)) & 0xFFu;
            uint32_t p0 = sub * 2u;
            uint32_t p1 = p0 + 1u;
            s_W[wr][sub * 8u + wc4]      = unpack_q_i8x4((qh >> p0) & 0x01010101u, 1u, (tw8 >> wc4) & 1u);
            s_W[wr][sub * 8u + 4u + wc4] = unpack_q_i8x4((qh >> p1) & 0x01010101u, 1u, (tw8 >> (wc4 + 4u)) & 1u);
        }
    } else if constexpr (K_BITS == 3u) {
        uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 0u) * 16u + wc4 * 4u);
        uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 1u) * 16u + wc4 * 4u);
        uint32_t qh   = *reinterpret_cast<const uint32_t*>(blk + 64u + gh * 16u + wc4 * 4u);
        uint32_t tw4  = *reinterpret_cast<const uint32_t*>(blk + 96u + gh * 4u);
        uint32_t t0 = tw4 & 0xFFu;
        uint32_t t1 = (tw4 >> 8u) & 0xFFu;
        uint32_t t2 = (tw4 >> 16u) & 0xFFu;
        uint32_t t3 = (tw4 >> 24u) & 0xFFu;
        s_W[wr][0u * 8u + wc4]      = unpack_q_i8x4((raw0 & 0x03030303u) | ((qh & 0x01010101u) << 2u), 7u, (t0 >> wc4) & 1u);
        s_W[wr][0u * 8u + 4u + wc4] = unpack_q_i8x4(((raw0 >> 2u) & 0x03030303u) | (((qh >> 1u) & 0x01010101u) << 2u), 7u, (t0 >> (wc4 + 4u)) & 1u);
        s_W[wr][1u * 8u + wc4]      = unpack_q_i8x4(((raw0 >> 4u) & 0x03030303u) | (((qh >> 2u) & 0x01010101u) << 2u), 7u, (t1 >> wc4) & 1u);
        s_W[wr][1u * 8u + 4u + wc4] = unpack_q_i8x4(((raw0 >> 6u) & 0x03030303u) | (((qh >> 3u) & 0x01010101u) << 2u), 7u, (t1 >> (wc4 + 4u)) & 1u);
        s_W[wr][2u * 8u + wc4]      = unpack_q_i8x4((raw1 & 0x03030303u) | (((qh >> 4u) & 0x01010101u) << 2u), 7u, (t2 >> wc4) & 1u);
        s_W[wr][2u * 8u + 4u + wc4] = unpack_q_i8x4(((raw1 >> 2u) & 0x03030303u) | (((qh >> 5u) & 0x01010101u) << 2u), 7u, (t2 >> (wc4 + 4u)) & 1u);
        s_W[wr][3u * 8u + wc4]      = unpack_q_i8x4(((raw1 >> 4u) & 0x03030303u) | (((qh >> 6u) & 0x01010101u) << 2u), 7u, (t3 >> wc4) & 1u);
        s_W[wr][3u * 8u + 4u + wc4] = unpack_q_i8x4(((raw1 >> 6u) & 0x03030303u) | (((qh >> 7u) & 0x01010101u) << 2u), 7u, (t3 >> (wc4 + 4u)) & 1u);
    } else {
        uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 0u) * 16u + wc4 * 4u);
        uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + (gh * 2u + 1u) * 16u + wc4 * 4u);
        uint32_t tw4  = *reinterpret_cast<const uint32_t*>(blk + 64u + gh * 4u);
        uint32_t t0 = tw4 & 0xFFu;
        uint32_t t1 = (tw4 >> 8u) & 0xFFu;
        uint32_t t2 = (tw4 >> 16u) & 0xFFu;
        uint32_t t3 = (tw4 >> 24u) & 0xFFu;
        s_W[wr][0u * 8u + wc4]      = unpack_q_i8x4(raw0 & 0x03030303u, 3u, (t0 >> wc4) & 1u);
        s_W[wr][0u * 8u + 4u + wc4] = unpack_q_i8x4((raw0 >> 2u) & 0x03030303u, 3u, (t0 >> (wc4 + 4u)) & 1u);
        s_W[wr][1u * 8u + wc4]      = unpack_q_i8x4((raw0 >> 4u) & 0x03030303u, 3u, (t1 >> wc4) & 1u);
        s_W[wr][1u * 8u + 4u + wc4] = unpack_q_i8x4((raw0 >> 6u) & 0x03030303u, 3u, (t1 >> (wc4 + 4u)) & 1u);
        s_W[wr][2u * 8u + wc4]      = unpack_q_i8x4(raw1 & 0x03030303u, 3u, (t2 >> wc4) & 1u);
        s_W[wr][2u * 8u + 4u + wc4] = unpack_q_i8x4((raw1 >> 2u) & 0x03030303u, 3u, (t2 >> (wc4 + 4u)) & 1u);
        s_W[wr][3u * 8u + wc4]      = unpack_q_i8x4((raw1 >> 4u) & 0x03030303u, 3u, (t3 >> wc4) & 1u);
        s_W[wr][3u * 8u + 4u + wc4] = unpack_q_i8x4((raw1 >> 6u) & 0x03030303u, 3u, (t3 >> (wc4 + 4u)) & 1u);
    }
}

template <uint32_t K_BITS>
__device__ __forceinline__ void unpack_w32_i8_pair(
    const uint8_t* __restrict__ blk,
    uint32_t g, uint32_t c4,
    uint32_t& a_lo, uint32_t& a_hi,
    uint32_t lane = 0u,
    uint32_t f24_reg = 0u,
    const uint32_t* s_f600 = nullptr
) {
    if constexpr (K_BITS == 4u) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[128u + g]);
        a_lo = unpack_q_i8x4(raw & 0x0F0F0F0Fu, 15u, (tw8 >> c4) & 1u);
        a_hi = unpack_q_i8x4((raw >> 4u) & 0x0F0F0F0Fu, 15u, (tw8 >> (c4 + 4u)) & 1u);
    } else if constexpr (K_BITS == 5u) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + c4 * 4u);
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 128u + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[160u + g]);
        a_lo = unpack_q_i8x4((raw & 0x0F0F0F0Fu) | (((qh >> p0) & 0x01010101u) << 4u), 31u, (tw8 >> c4) & 1u);
        a_hi = unpack_q_i8x4(((raw >> 4u) & 0x0F0F0F0Fu) | (((qh >> p1) & 0x01010101u) << 4u), 31u, (tw8 >> (c4 + 4u)) & 1u);
    } else if constexpr (K_BITS == 1u) {
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[32u + g]);
        a_lo = unpack_q_i8x4((qh >> p0) & 0x01010101u, 1u, (tw8 >> c4) & 1u);
        a_hi = unpack_q_i8x4((qh >> p1) & 0x01010101u, 1u, (tw8 >> (c4 + 4u)) & 1u);
    } else if constexpr (K_BITS == 24u) {
        const uint32_t quad_base = lane & ~3u;
        uint32_t u = (c4 < 3u) ? uint32_t(*reinterpret_cast<const uint16_t*>(blk + g * 6u + c4 * 2u)) : 0u;
        uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 0u);
        uint32_t u1 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 1u);
        uint32_t u2 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 2u);
        uint32_t w_lo = u0 | ((u1 & 0xFFu) << 16u);
        uint32_t w_hi = (u1 >> 8u) | (u2 << 8u);
        uint32_t sh = c4 * 6u;
        a_lo = s_f600[(w_lo >> sh) & 63u];
        a_hi = s_f600[(w_hi >> sh) & 63u];
    } else if constexpr (K_BITS == 60u) {
        const uint32_t quad_base = lane & ~3u;
        uint2 v = (c4 == 0u) ? *reinterpret_cast<const uint2*>(blk + g * 8u) : make_uint2(0u, 0u);
        uint32_t vx = __shfl_sync(0xFFFFFFFFu, v.x, quad_base);
        uint32_t vy = __shfl_sync(0xFFFFFFFFu, v.y, quad_base);
        uint32_t sh = c4 * 8u;
        a_lo = s_f600[(vx >> sh) & 255u];
        a_hi = s_f600[(vy >> sh) & 255u];
    } else if constexpr (K_BITS == 102u) {
        const uint32_t quad_base = lane & ~3u;
        const bool is_odd = (g & 1u) != 0u;
        const uint32_t base = (g >> 1u) * 20u + (is_odd ? 8u : 0u);
        uint32_t u = (c4 < 3u) ? *reinterpret_cast<const uint32_t*>(blk + base + c4 * 4u) : 0u;
        uint32_t r0 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 0u);
        uint32_t r1 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 1u);
        uint32_t r2 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 2u);
        uint32_t p0, p1, p2, p3;
        unpack_c2g_u3(r0, r1, r2, is_odd, p0, p1, p2, p3);
        uint32_t p_lo = (c4 < 2u) ? p0 : p1;
        uint32_t p_hi = (c4 < 2u) ? p2 : p3;
        uint32_t second = c4 & 1u;
        a_lo = decode_c2g_half_base_smem(p_lo, second, s_f600);
        a_hi = decode_c2g_half_base_smem(p_hi, second, s_f600);
    } else if constexpr (K_BITS == 103u) {
        const uint32_t quad_base = lane & ~3u;
        const uint32_t base = g * 12u;
        uint32_t u = (c4 < 3u) ? *reinterpret_cast<const uint32_t*>(blk + base + c4 * 4u) : 0u;
        uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 0u);
        uint32_t u1 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 1u);
        uint32_t u2 = __shfl_sync(0xFFFFFFFFu, u, quad_base + 2u);
        uint32_t p0, p1, p2, p3;
        unpack_c3g_u3(u0, u1, u2, p0, p1, p2, p3);
        uint32_t p_lo = (c4 < 2u) ? p0 : p1;
        uint32_t p_hi = (c4 < 2u) ? p2 : p3;
        uint32_t second = c4 & 1u;
        a_lo = decode_c3g_half_ht_smem(p_lo, second, s_f600);
        a_hi = decode_c3g_half_ht_smem(p_hi, second, s_f600);
    } else if constexpr (K_BITS == 2u) {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + pair * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[64u + g]);
        a_lo = unpack_q_i8x4((raw >> sh0) & 0x03030303u, 3u, (tw8 >> c4) & 1u);
        a_hi = unpack_q_i8x4((raw >> sh1) & 0x03030303u, 3u, (tw8 >> (c4 + 4u)) & 1u);
    } else {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + pair * 16u + c4 * 4u);
        uint32_t qh  = *reinterpret_cast<const uint32_t*>(blk + 64u + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[96u + g]);
        a_lo = unpack_q_i8x4(((raw >> sh0) & 0x03030303u) | (((qh >> p0) & 0x01010101u) << 2u), 7u, (tw8 >> c4) & 1u);
        a_hi = unpack_q_i8x4(((raw >> sh1) & 0x03030303u) | (((qh >> p1) & 0x01010101u) << 2u), 7u, (tw8 >> (c4 + 4u)) & 1u);
    }
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void twist_u32_to_half4(
    uint32_t u_packed, int32_t max_odd, uint32_t tw, float w_sc, __half* dst
) {
    int32_t q0 = int32_t((u_packed & 0xFFu) << 1u) - max_odd;
    int32_t q1 = int32_t(((u_packed >> 8u) & 0xFFu) << 1u) - max_odd;
    int32_t q2 = int32_t(((u_packed >> 16u) & 0xFFu) << 1u) - max_odd;
    int32_t q3 = int32_t(((u_packed >> 24u) & 0xFFu) << 1u) - max_odd;
    int32_t w0 = tw ? (-q0 + q1) : q0;
    int32_t w1 = tw ? (-q0 - q1) : q1;
    int32_t w2 = tw ? (-q2 + q3) : q2;
    int32_t w3 = tw ? (-q2 - q3) : q3;
    __half2 h0 = __floats2half2_rn(float(w0) * w_sc, float(w1) * w_sc);
    __half2 h1 = __floats2half2_rn(float(w2) * w_sc, float(w3) * w_sc);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst) = packed;
}

template <uint32_t K_BITS>
__device__ __forceinline__ void unpack_w32_chunk(
    const uint8_t* __restrict__ blk,
    uint32_t g, uint32_t c4, float w_sc,
    __half* dst_lo, __half* dst_hi
) {
    if constexpr (K_BITS == 4u) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[128u + g]);
        twist_u32_to_half4(raw & 0x0F0F0F0Fu, 15, (tw8 >> c4) & 1u, w_sc, dst_lo);
        twist_u32_to_half4((raw >> 4u) & 0x0F0F0F0Fu, 15, (tw8 >> (c4 + 4u)) & 1u, w_sc, dst_hi);
    } else if constexpr (K_BITS == 5u) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + g * 16u + c4 * 4u);
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 128u + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[160u + g]);
        twist_u32_to_half4((raw & 0x0F0F0F0Fu) | (((qh >> p0) & 0x01010101u) << 4u), 31, (tw8 >> c4) & 1u, w_sc, dst_lo);
        twist_u32_to_half4(((raw >> 4u) & 0x0F0F0F0Fu) | (((qh >> p1) & 0x01010101u) << 4u), 31, (tw8 >> (c4 + 4u)) & 1u, w_sc, dst_hi);
    } else if constexpr (K_BITS == 1u) {
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[32u + g]);
        twist_u32_to_half4((qh >> p0) & 0x01010101u, 1, (tw8 >> c4) & 1u, w_sc, dst_lo);
        twist_u32_to_half4((qh >> p1) & 0x01010101u, 1, (tw8 >> (c4 + 4u)) & 1u, w_sc, dst_hi);
    } else if constexpr (K_BITS == 24u) {
        uint32_t w_lo, w_hi;
        load_f24_g8(blk, g, w_lo, w_hi);
        uint32_t sh = c4 * 6u;
        i8x4_to_half4(__ldg(&F24_LUT_I8X4[(w_lo >> sh) & 63u]), w_sc, dst_lo);
        i8x4_to_half4(__ldg(&F24_LUT_I8X4[(w_hi >> sh) & 63u]), w_sc, dst_hi);
    } else if constexpr (K_BITS == 60u) {
        i8x4_to_half4(__ldg(&F600_LUT_I8X4[blk[g * 8u + c4]]), w_sc, dst_lo);
        i8x4_to_half4(__ldg(&F600_LUT_I8X4[blk[g * 8u + 4u + c4]]), w_sc, dst_hi);
    } else if constexpr (K_BITS == 102u) {
        uint32_t p0, p1, p2, p3;
        load_c2g_g8(blk, g, p0, p1, p2, p3);
        uint32_t p_lo = (c4 < 2u) ? p0 : p1;
        uint32_t p_hi = (c4 < 2u) ? p2 : p3;
        uint32_t second = c4 & 1u;
        i8x4_to_half4(decode_c2g_half_ldg(p_lo, second), w_sc, dst_lo);
        i8x4_to_half4(decode_c2g_half_ldg(p_hi, second), w_sc, dst_hi);
    } else if constexpr (K_BITS == 103u) {
        uint32_t p0, p1, p2, p3;
        load_c3g_g8(blk, g, p0, p1, p2, p3);
        uint32_t p_lo = (c4 < 2u) ? p0 : p1;
        uint32_t p_hi = (c4 < 2u) ? p2 : p3;
        uint32_t second = c4 & 1u;
        i8x4_to_half4(decode_c3g_half_base_ldg(p_lo, second), w_sc, dst_lo);
        i8x4_to_half4(decode_c3g_half_base_ldg(p_hi, second), w_sc, dst_hi);
    } else if constexpr (K_BITS == 2u) {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + pair * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[64u + g]);
        twist_u32_to_half4((raw >> sh0) & 0x03030303u, 3, (tw8 >> c4) & 1u, w_sc, dst_lo);
        twist_u32_to_half4((raw >> sh1) & 0x03030303u, 3, (tw8 >> (c4 + 4u)) & 1u, w_sc, dst_hi);
    } else {
        uint32_t pair = g >> 1;
        uint32_t sh0 = (g & 1u) * 4u;
        uint32_t sh1 = sh0 + 2u;
        uint32_t h_idx = g >> 2;
        uint32_t p0 = (g & 3u) * 2u;
        uint32_t p1 = p0 + 1u;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + pair * 16u + c4 * 4u);
        uint32_t qh  = *reinterpret_cast<const uint32_t*>(blk + 64u + h_idx * 16u + c4 * 4u);
        uint32_t tw8 = uint32_t(blk[96u + g]);
        twist_u32_to_half4(((raw >> sh0) & 0x03030303u) | (((qh >> p0) & 0x01010101u) << 2u), 7, (tw8 >> c4) & 1u, w_sc, dst_lo);
        twist_u32_to_half4(((raw >> sh1) & 0x03030303u) | (((qh >> p1) & 0x01010101u) << 2u), 7, (tw8 >> (c4 + 4u)) & 1u, w_sc, dst_hi);
    }
}

union MatmatSmem {
    struct {
        __half W[64][40];
        __half X[64][40];
    } ab;
    float out[32][64];
};

template <uint32_t K_BITS, uint32_t TILE_N = 32u>
__global__ void twindragon_htwist_dot_grouped_matmat(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    HTwistMatvecParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Zero-W-smem INT8 Tensor Core (mma.sync.aligned.m16n8k32) 64xTILE_N Dense/Attn GEMM:
    //   TILE_N == 16: 4 warps (128 threads, 4x1) -> 0% idle warps & 2x occupancy for b=2..16!
    //   TILE_N == 32: 8 warps (256 threads, 4x2) -> 64x32 tile for b=17..63.
    static_assert(TILE_N == 16u || TILE_N == 32u, "TILE_N must be 16 or 32");
    const uint32_t r_base = blockIdx.x * 64u;
    const uint32_t t_base = blockIdx.y * TILE_N;
    if (r_base >= p.rows || t_base >= p.batch) return;

    const uint32_t tid   = threadIdx.x; // 128 (TILE_N=16) or 256 (TILE_N=32) threads
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg_m  = (TILE_N == 16u) ? sg_id : (sg_id >> 1); // 0..3 -> 16 rows
    const uint32_t sg_n  = (TILE_N == 16u) ? 0u    : (sg_id & 1u); // 0 (or 0..1) -> 16 tokens
    const uint32_t grp   = lane >> 2;  // 0..7
    const uint32_t c4    = lane & 3u;  // 0..3

    const uint32_t row0 = r_base + sg_m * 16u + grp;
    const uint32_t row8 = row0 + 8u;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);

    const uint32_t n_off = sg_n * 16u;
    const uint32_t c0 = n_off + c4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c0 + 9u;

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;
    const uint32_t tile_n = (TILE_N < p.batch - t_base) ? TILE_N : (p.batch - t_base);

    const uint32_t n_splits = gridDim.z;
    const uint32_t split_id = blockIdx.z;
    const uint32_t sb_per_split = (nb + n_splits - 1u) / n_splits;
    const uint32_t b_start = split_id * sb_per_split;
    const uint32_t b_end   = (b_start + sb_per_split < nb) ? (b_start + sb_per_split) : nb;
    if (b_start >= b_end) return;

    const uint8_t* r0_ptr = ok0 ? (data + size_t(row0) * row_bytes) : data;
    const uint8_t* r8_ptr = ok8 ? (data + size_t(row8) * row_bytes) : data;
    const __half*  s0_ptr = ok0 ? (w_scales + size_t(row0) * ng) : w_scales;
    const __half*  s8_ptr = ok8 ? (w_scales + size_t(row8) * ng) : w_scales;

    __shared__ __align__(16) int32_t s_x[TILE_N][132];  // 2 superblocks (128 words) per chunk, zero bank conflicts
    __shared__ float   s_xsc[TILE_N][16];
    __shared__ PolyLutSmem<K_BITS> s_poly;
    const uint32_t f24_reg = 0u;
    constexpr uint32_t N_THREADS = (TILE_N == 16u) ? 128u : 256u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, N_THREADS);
    }

    float a0_0 = 0.0f, a0_1 = 0.0f, a8_0 = 0.0f, a8_1 = 0.0f;
    float a0_2 = 0.0f, a0_3 = 0.0f, a8_2 = 0.0f, a8_3 = 0.0f;

    const uint32_t lt_base = tid >> 5;   // 0..3 (TILE_N=16) or 0..7 (TILE_N=32)
    const uint32_t lw4     = tid & 31u;  // 0..31 (int4 = 4 int32s -> 128 words)
    constexpr uint32_t TP_STEP = (TILE_N == 16u) ? 4u : 8u;

    for (uint32_t b_base = b_start; b_base < b_end; b_base += 2u) {
        const uint32_t b_cnt = (2u < b_end - b_base) ? 2u : (b_end - b_base);
        const uint32_t n_words4 = b_cnt * 16u; // 16 or 32 int4s
        const uint32_t ng_chunk = b_cnt * gpb;

        #pragma unroll
        for (uint32_t tp = 0u; tp < TILE_N; tp += TP_STEP) {
            uint32_t tl = tp + lt_base;
            uint32_t x_col4 = b_base * 64u + lw4 * 4u;
            if (tl < tile_n && lw4 < n_words4 && x_col4 < x4_stride) {
                int4 xv = *reinterpret_cast<const int4*>(x4 + size_t(t_base + tl) * x4_stride + x_col4);
                *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = xv;
            } else {
                *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = make_int4(0, 0, 0, 0);
            }
        }
        {
            uint32_t i0 = tid, i1 = tid + N_THREADS;
            uint32_t t0 = i0 >> 4, g0 = i0 & 15u;
            uint32_t t1 = i1 >> 4, g1 = i1 & 15u;
            uint32_t g0_abs = b_base * gpb + g0;
            uint32_t g1_abs = b_base * gpb + g1;
            s_xsc[t0][g0] = (t0 < tile_n && g0 < ng_chunk && g0_abs < ng) ? x_scales[size_t(t_base + t0) * ng + g0_abs] : 0.0f;
            s_xsc[t1][g1] = (t1 < tile_n && g1 < ng_chunk && g1_abs < ng) ? x_scales[size_t(t_base + t1) * ng + g1_abs] : 0.0f;
        }
        __syncthreads();

        if (n_off < tile_n) {
            const bool has_hi = (n_off + 8u < tile_n);
            if (gpb == 2u) {
                for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
                    const uint32_t b = b_base + b_loc;
                    const uint8_t* blk0 = ok0 ? (r0_ptr + size_t(b) * stride) : r0_ptr;
                    const uint8_t* blk8 = ok8 ? (r8_ptr + size_t(b) * stride) : r8_ptr;
                    #pragma unroll
                    for (uint32_t gh = 0u; gh < 2u; ++gh) {
                        const uint32_t g_idx = b * 2u + gh;
                        if (g_idx >= ng) break;
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            const uint32_t g = gh * 4u + sub;
                            uint32_t wa0, wa1, wa2, wa3;
                            unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_poly.ptr());
                            unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_poly.ptr());
                            const uint32_t x_off = b_loc * 64u + g * 8u;
                            uint32_t b0_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + c4]);
                            uint32_t b1_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + 4u + c4]);
                            mma_s8_m16n8k32(d0, d1, d2, d3, wa0, wa1, wa2, wa3, b0_lo, b1_lo);
                            if (has_hi) {
                                uint32_t b0_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + c4]);
                                uint32_t b1_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + 4u + c4]);
                                mma_s8_m16n8k32(e0, e1, e2, e3, wa0, wa1, wa2, wa3, b0_hi, b1_hi);
                            }
                        }
                        const uint32_t sc_loc = b_loc * 2u + gh;
                        const float wsc0 = ok0 ? __half2float(s0_ptr[g_idx]) : 0.0f;
                        const float wsc8 = ok8 ? __half2float(s8_ptr[g_idx]) : 0.0f;
                        const float x0 = s_xsc[c0][sc_loc], x1 = s_xsc[c1][sc_loc];
                        a0_0 = fmaf(float(d0), wsc0 * x0, a0_0); a0_1 = fmaf(float(d1), wsc0 * x1, a0_1);
                        a8_0 = fmaf(float(d2), wsc8 * x0, a8_0); a8_1 = fmaf(float(d3), wsc8 * x1, a8_1);
                        if (has_hi) {
                            const float x2 = s_xsc[c2][sc_loc], x3 = s_xsc[c3][sc_loc];
                            a0_2 = fmaf(float(e0), wsc0 * x2, a0_2); a0_3 = fmaf(float(e1), wsc0 * x3, a0_3);
                            a8_2 = fmaf(float(e2), wsc8 * x2, a8_2); a8_3 = fmaf(float(e3), wsc8 * x3, a8_3);
                        }
                    }
                }
            } else if (gpb == 4u) {
                for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
                    const uint32_t b = b_base + b_loc;
                    const uint8_t* blk0 = ok0 ? (r0_ptr + size_t(b) * stride) : r0_ptr;
                    const uint8_t* blk8 = ok8 ? (r8_ptr + size_t(b) * stride) : r8_ptr;
                    #pragma unroll
                    for (uint32_t gh = 0u; gh < 4u; ++gh) {
                        const uint32_t g_idx = b * 4u + gh;
                        if (g_idx >= ng) break;
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t g = gh * 2u + sub;
                            uint32_t wa0, wa1, wa2, wa3;
                            unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_poly.ptr());
                            unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_poly.ptr());
                            const uint32_t x_off = b_loc * 64u + g * 8u;
                            uint32_t b0_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + c4]);
                            uint32_t b1_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + 4u + c4]);
                            mma_s8_m16n8k32(d0, d1, d2, d3, wa0, wa1, wa2, wa3, b0_lo, b1_lo);
                            if (has_hi) {
                                uint32_t b0_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + c4]);
                                uint32_t b1_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + 4u + c4]);
                                mma_s8_m16n8k32(e0, e1, e2, e3, wa0, wa1, wa2, wa3, b0_hi, b1_hi);
                            }
                        }
                        const uint32_t sc_loc = b_loc * 4u + gh;
                        const float wsc0 = ok0 ? __half2float(s0_ptr[g_idx]) : 0.0f;
                        const float wsc8 = ok8 ? __half2float(s8_ptr[g_idx]) : 0.0f;
                        const float x0 = s_xsc[c0][sc_loc], x1 = s_xsc[c1][sc_loc];
                        a0_0 = fmaf(float(d0), wsc0 * x0, a0_0); a0_1 = fmaf(float(d1), wsc0 * x1, a0_1);
                        a8_0 = fmaf(float(d2), wsc8 * x0, a8_0); a8_1 = fmaf(float(d3), wsc8 * x1, a8_1);
                        if (has_hi) {
                            const float x2 = s_xsc[c2][sc_loc], x3 = s_xsc[c3][sc_loc];
                            a0_2 = fmaf(float(e0), wsc0 * x2, a0_2); a0_3 = fmaf(float(e1), wsc0 * x3, a0_3);
                            a8_2 = fmaf(float(e2), wsc8 * x2, a8_2); a8_3 = fmaf(float(e3), wsc8 * x3, a8_3);
                        }
                    }
                }
            } else {
                for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
                    const uint32_t b = b_base + b_loc;
                    const uint8_t* blk0 = ok0 ? (r0_ptr + size_t(b) * stride) : r0_ptr;
                    const uint8_t* blk8 = ok8 ? (r8_ptr + size_t(b) * stride) : r8_ptr;
                    #pragma unroll
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        const uint32_t g_idx = b * 8u + g;
                        if (g_idx >= ng) break;
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                        uint32_t wa0, wa1, wa2, wa3;
                        unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_poly.ptr());
                        unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_poly.ptr());
                        const uint32_t x_off = b_loc * 64u + g * 8u;
                        uint32_t b0_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + c4]);
                        uint32_t b1_lo = static_cast<uint32_t>(s_x[n_off + grp][x_off + 4u + c4]);
                        mma_s8_m16n8k32(d0, d1, d2, d3, wa0, wa1, wa2, wa3, b0_lo, b1_lo);
                        if (has_hi) {
                            uint32_t b0_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + c4]);
                            uint32_t b1_hi = static_cast<uint32_t>(s_x[n_off + 8u + grp][x_off + 4u + c4]);
                            mma_s8_m16n8k32(e0, e1, e2, e3, wa0, wa1, wa2, wa3, b0_hi, b1_hi);
                        }
                        const uint32_t sc_loc = b_loc * 8u + g;
                        const float wsc0 = ok0 ? __half2float(s0_ptr[g_idx]) : 0.0f;
                        const float wsc8 = ok8 ? __half2float(s8_ptr[g_idx]) : 0.0f;
                        const float x0 = s_xsc[c0][sc_loc], x1 = s_xsc[c1][sc_loc];
                        a0_0 = fmaf(float(d0), wsc0 * x0, a0_0); a0_1 = fmaf(float(d1), wsc0 * x1, a0_1);
                        a8_0 = fmaf(float(d2), wsc8 * x0, a8_0); a8_1 = fmaf(float(d3), wsc8 * x1, a8_1);
                        if (has_hi) {
                            const float x2 = s_xsc[c2][sc_loc], x3 = s_xsc[c3][sc_loc];
                            a0_2 = fmaf(float(e0), wsc0 * x2, a0_2); a0_3 = fmaf(float(e1), wsc0 * x3, a0_3);
                            a8_2 = fmaf(float(e2), wsc8 * x2, a8_2); a8_3 = fmaf(float(e3), wsc8 * x3, a8_3);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n_off >= tile_n) return;
    if (n_splits > 1u) {
        if (ok0) {
            if (c0 < tile_n) atomicAdd(&out[size_t(t_base + c0) * p.rows + row0], a0_0);
            if (c1 < tile_n) atomicAdd(&out[size_t(t_base + c1) * p.rows + row0], a0_1);
            if (c2 < tile_n) atomicAdd(&out[size_t(t_base + c2) * p.rows + row0], a0_2);
            if (c3 < tile_n) atomicAdd(&out[size_t(t_base + c3) * p.rows + row0], a0_3);
        }
        if (ok8) {
            if (c0 < tile_n) atomicAdd(&out[size_t(t_base + c0) * p.rows + row8], a8_0);
            if (c1 < tile_n) atomicAdd(&out[size_t(t_base + c1) * p.rows + row8], a8_1);
            if (c2 < tile_n) atomicAdd(&out[size_t(t_base + c2) * p.rows + row8], a8_2);
            if (c3 < tile_n) atomicAdd(&out[size_t(t_base + c3) * p.rows + row8], a8_3);
        }
    } else {
        if (ok0) {
            if (c0 < tile_n) { size_t i = size_t(t_base + c0) * p.rows + row0; if (p.add_residual) out[i] += a0_0; else out[i] = a0_0; }
            if (c1 < tile_n) { size_t i = size_t(t_base + c1) * p.rows + row0; if (p.add_residual) out[i] += a0_1; else out[i] = a0_1; }
            if (c2 < tile_n) { size_t i = size_t(t_base + c2) * p.rows + row0; if (p.add_residual) out[i] += a0_2; else out[i] = a0_2; }
            if (c3 < tile_n) { size_t i = size_t(t_base + c3) * p.rows + row0; if (p.add_residual) out[i] += a0_3; else out[i] = a0_3; }
        }
        if (ok8) {
            if (c0 < tile_n) { size_t i = size_t(t_base + c0) * p.rows + row8; if (p.add_residual) out[i] += a8_0; else out[i] = a8_0; }
            if (c1 < tile_n) { size_t i = size_t(t_base + c1) * p.rows + row8; if (p.add_residual) out[i] += a8_1; else out[i] = a8_1; }
            if (c2 < tile_n) { size_t i = size_t(t_base + c2) * p.rows + row8; if (p.add_residual) out[i] += a8_2; else out[i] = a8_2; }
            if (c3 < tile_n) { size_t i = size_t(t_base + c3) * p.rows + row8; if (p.add_residual) out[i] += a8_3; else out[i] = a8_3; }
        }
    }
#else
    (void)data; (void)w_scales; (void)x4; (void)x_scales; (void)out; (void)p;
#endif
}

template <uint32_t K_BITS>
__global__ void __launch_bounds__(256, 2) twindragon_htwist_dot_grouped_matmat_64x64(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    HTwistMatvecParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 2-Stage Software-Pipelined cp.async + Cooperative-sW INT8 Tensor Core 64x64 Dense/Attn Prefill:
    // Prefetches next step's raw weights, w_scales, x_scales, and cp.async s_X BEFORE Tensor Core MMA
    // so HBM/L2 latency is hidden behind MMA, and stages w_scales into s_wsc[2][64][4] (1 KB).
    const uint32_t r_base = blockIdx.x * 64u;
    const uint32_t t_base = blockIdx.y * 64u;
    if (r_base >= p.rows || t_base >= p.batch) return;

    const uint32_t tid   = threadIdx.x; // 256 threads
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg_m  = sg_id >> 1; // 0..3 -> 16 rows
    const uint32_t sg_n  = sg_id & 1u; // 0..1 -> 32 tokens
    const uint32_t grp   = lane >> 2;  // 0..7
    const uint32_t c4    = lane & 3u;  // 0..3

    const uint32_t w_r0  = sg_m * 16u + grp;
    const uint32_t w_r8  = w_r0 + 8u;
    const uint32_t row0  = r_base + w_r0;
    const uint32_t row8  = r_base + w_r8;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);

    const uint32_t n_off = sg_n * 32u;
    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;
    const uint32_t tile_n = (64u < p.batch - t_base) ? 64u : (p.batch - t_base);

    __shared__ __align__(16) uint32_t s_W[2][64][36];   // 18.4 KB
    __shared__ __align__(16) uint32_t s_X[2][64][36];   // 18.4 KB
    __shared__ float                  s_xsc[2][64][4];  //  2.0 KB
    __shared__ __half                 s_wsc[2][64][4];  //  1.0 KB
    __shared__ PolyLutSmem<K_BITS>    s_poly;           //  256 B F24 / 1 KB F600 / 4 B otherwise
    const uint32_t f24_reg = 0u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 256u);
        __syncthreads();
    }

    float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float a8[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t lt_base = tid >> 3; // 0..31 (32 tokens/pass, 2 passes = 64 tokens)
    const uint32_t lw4     = tid & 7u; // 0..7  (8 int4s = 32 int32 words = 128 cols)
    const uint32_t wr      = tid >> 2; // 0..63
    const uint32_t wc4     = tid & 3u; // 0..3
    const uint32_t sc_lim  = (gpb == 2u) ? 1u : ((gpb == 4u) ? 2u : 4u);
    const bool w_row_ok    = (r_base + wr < p.rows);
    const bool p_wsc       = (w_row_ok && wc4 < sc_lim);
    const bool p_xsc       = (wr < tile_n && wc4 < sc_lim);
    const __half* wsc_row  = w_row_ok ? (w_scales + size_t(r_base + wr) * ng) : w_scales;
    const float*  xsc_row  = (wr < tile_n) ? (x_scales + size_t(t_base + wr) * ng) : x_scales;

    auto issue_x_async = [&](uint32_t stage, uint32_t step) {
        const uint32_t col_off = step * 32u + lw4 * 4u;
        const uint32_t tl0 = lt_base;
        const uint32_t tl1 = lt_base + 32u;
        const bool p0 = (tl0 < tile_n && col_off < x4_stride);
        const bool p1 = (tl1 < tile_n && col_off < x4_stride);
        cp_async_cg_16(&s_X[stage][tl0][lw4 * 4u], p0 ? (x4 + size_t(t_base + tl0) * x4_stride + col_off) : x4, p0);
        cp_async_cg_16(&s_X[stage][tl1][lw4 * 4u], p1 ? (x4 + size_t(t_base + tl1) * x4_stride + col_off) : x4, p1);
        cp_async_commit();
    };

    const uint32_t total_steps = nb * 2u;

    // Prologue: stage 0 (unpacked directly into s_W[0] without keeping rw live across MMA -> lower register pressure!)
    issue_x_async(0u, 0u);
    coop_unpack_w128_to_smem<K_BITS>(data, row_bytes, r_base, p.rows, 0u, stride, 0u, tid, s_W[0], f24_reg, s_poly.ptr());
    {
        const uint32_t g0 = (gpb == 2u) ? 0u : wc4;
        s_wsc[0][wr][wc4] = (p_wsc && g0 < ng) ? wsc_row[g0] : __float2half(0.0f);
        s_xsc[0][wr][wc4] = (p_xsc && g0 < ng) ? xsc_row[g0] : 0.0f;
    }
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);

        if (has_next) {
            issue_x_async(nxt, step + 1u);
        }

        if (gpb == 2u) {
            int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t x_off = sub * 8u;
                uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                    uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                    mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                }
            }
            const float wsc0 = __half2float(s_wsc[cur][w_r0][0]);
            const float wsc8 = __half2float(s_wsc[cur][w_r8][0]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col = n_off + nt * 8u + c4 * 2u;
                const float x0 = s_xsc[cur][col][0];
                const float x1 = s_xsc[cur][col + 1u][0];
                a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
            }
        } else if (gpb == 4u) {
            #pragma unroll
            for (uint32_t gh = 0u; gh < 2u; ++gh) {
                int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t x_off = (gh * 2u + s) * 8u;
                    uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                    uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                    uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                    uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                        uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                        mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                    }
                }
                const float wsc0 = __half2float(s_wsc[cur][w_r0][gh]);
                const float wsc8 = __half2float(s_wsc[cur][w_r8][gh]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t col = n_off + nt * 8u + c4 * 2u;
                    const float x0 = s_xsc[cur][col][gh];
                    const float x1 = s_xsc[cur][col + 1u][gh];
                    a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                    a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                    a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                    a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                const uint32_t x_off = sub * 8u;
                uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                    uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                    mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                }
                const float wsc0 = __half2float(s_wsc[cur][w_r0][sub]);
                const float wsc8 = __half2float(s_wsc[cur][w_r8][sub]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t col = n_off + nt * 8u + c4 * 2u;
                    const float x0 = s_xsc[cur][col][sub];
                    const float x1 = s_xsc[cur][col + 1u][sub];
                    a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                    a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                    a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                    a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
                }
            }
        }

        if (has_next) {
            const uint32_t ns = step + 1u;
            const uint32_t g_abs = (gpb == 2u) ? ns : ((gpb == 4u) ? (ns * 2u + wc4) : (ns * 4u + wc4));
            coop_unpack_w128_to_smem<K_BITS>(data, row_bytes, r_base, p.rows, ns >> 1, stride, ns & 1u, tid, s_W[nxt], f24_reg, s_poly.ptr());
            s_wsc[nxt][wr][wc4] = (p_wsc && g_abs < ng) ? wsc_row[g_abs] : __float2half(0.0f);
            s_xsc[nxt][wr][wc4] = (p_xsc && g_abs < ng) ? xsc_row[g_abs] : 0.0f;
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if (ok0) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t col = n_off + nt * 8u + c4 * 2u;
            if (col < tile_n)      { size_t i = size_t(t_base + col) * p.rows + row0;      if (p.add_residual) out[i] += a0[nt * 2u + 0u]; else out[i] = a0[nt * 2u + 0u]; }
            if (col + 1u < tile_n) { size_t i = size_t(t_base + col + 1u) * p.rows + row0; if (p.add_residual) out[i] += a0[nt * 2u + 1u]; else out[i] = a0[nt * 2u + 1u]; }
        }
    }
    if (ok8) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t col = n_off + nt * 8u + c4 * 2u;
            if (col < tile_n)      { size_t i = size_t(t_base + col) * p.rows + row8;      if (p.add_residual) out[i] += a8[nt * 2u + 0u]; else out[i] = a8[nt * 2u + 0u]; }
            if (col + 1u < tile_n) { size_t i = size_t(t_base + col + 1u) * p.rows + row8; if (p.add_residual) out[i] += a8[nt * 2u + 1u]; else out[i] = a8[nt * 2u + 1u]; }
        }
    }
#else
    (void)data; (void)w_scales; (void)x4; (void)x_scales; (void)out; (void)p;
#endif
}

// Fast streaming dequantization of any HTwist/Polytope CudaLinear [rows, cols] -> FP16 [rows, cols]
// Reuses exact coop_unpack_w128_to_smem<K_BITS> across all 7 bit-rates (K=1,2,3,4,5,24,60) and G32/G128.
template <uint32_t K_BITS>
__global__ void twindragon_dequant_htwist_to_f16(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    __half* __restrict__ out_f16,
    HTwistMatvecParams p
) {
    const uint32_t r_base = blockIdx.x * 64u;
    const uint32_t step   = blockIdx.y; // half-superblock 0..2*nb-1 (128 cols)
    if (r_base >= p.rows) return;

    const uint32_t tid = threadIdx.x; // 256 threads
    __shared__ __align__(16) uint32_t s_W[64][36];
    __shared__ PolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 256u);
        __syncthreads();
    }

    const size_t row_bytes = size_t(p.num_blocks) * p.block_stride;
    coop_unpack_w128_to_smem<K_BITS>(
        data, row_bytes, r_base, p.rows, step >> 1, p.block_stride, step & 1u,
        tid, s_W, 0u, s_poly.ptr()
    );
    __syncthreads();

    const uint32_t cols = p.num_blocks * 256u;
    const uint32_t r0_t = tid >> 3; // 0..31
    const uint32_t c8   = tid & 7u; // 0..7 (16 weights = 4 uint32s = 32B FP16 per thread, 100% coalesced)
    const uint32_t g_abs = (p.groups_per_block == 2u) ? step
                         : ((p.groups_per_block == 4u) ? (step * 2u + (c8 >> 2)) : (step * 4u + (c8 >> 1)));

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t rl  = r0_t + pass * 32u;
        const uint32_t row = r_base + rl;
        if (row < p.rows && g_abs < p.num_groups) {
            const float wsc = __half2float(w_scales[size_t(row) * p.num_groups + g_abs]);
            __half2* dst = reinterpret_cast<__half2*>(
                out_f16 + size_t(row) * cols + size_t(step) * 128u + c8 * 16u
            );
            __half2 hbuf[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t w4 = s_W[rl][c8 * 4u + j];
                float v0 = float(int8_t(w4 & 0xFFu)) * wsc;
                float v1 = float(int8_t((w4 >> 8u) & 0xFFu)) * wsc;
                float v2 = float(int8_t((w4 >> 16u) & 0xFFu)) * wsc;
                float v3 = float(int8_t((w4 >> 24u) & 0xFFu)) * wsc;
                hbuf[j * 2u + 0u] = __floats2half2_rn(v0, v1);
                hbuf[j * 2u + 1u] = __floats2half2_rn(v2, v3);
            }
            *reinterpret_cast<uint4*>(dst)      = *reinterpret_cast<const uint4*>(&hbuf[0]);
            *reinterpret_cast<uint4*>(dst + 4u) = *reinterpret_cast<const uint4*>(&hbuf[4]);
        }
    }
}

__global__ void twindragon_dequant_xq8_to_f16(
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ out_f16,
    uint32_t cols,
    uint32_t num_groups,
    uint32_t group_elems
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t idx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2u;
    if (idx2 >= cols) return;
    const uint32_t g = (group_elems == 32u) ? (idx2 >> 5) : ((group_elems == 64u) ? (idx2 >> 6) : (idx2 >> 7));
    const float sc = x_scales[size_t(tok) * num_groups + g];
    const size_t base = size_t(tok) * cols + idx2;
    const float v0 = float(x_q8[base]) * sc;
    const float v1 = float(x_q8[base + 1u]) * sc;
    *reinterpret_cast<__half2*>(out_f16 + base) = __floats2half2_rn(v0, v1);
}

// 1-thread GPU-side step-arg advance for zero-host-sync CUDA-Graphed multi-step greedy decode
__global__ void twindragon_chain_step_args(
    uint32_t* __restrict__ d_step_args,
    const uint32_t* __restrict__ b_argmax,
    uint32_t* __restrict__ out_slot
) {
    uint32_t tok = b_argmax[0];
    out_slot[0] = tok;
    d_step_args[0] = tok;
    d_step_args[1] = d_step_args[1] + 1u;
}

// =============================================================================
// 4. QKV Bias, QK-Norm + RoPE + KV Cache Write
// =============================================================================

__global__ void twindragon_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    uint32_t dim
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= dim) return;
    x[size_t(blockIdx.y) * dim + idx] += bias[idx];
}

__global__ void twindragon_qk_norm_rope_kv_write(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const uint32_t* __restrict__ d_pos,
    QkRopeKvParams p
) {
    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = p.n_q_heads + p.n_kv_heads;
    if (head_global >= total_heads) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t tok_pos = (d_pos ? d_pos[0] : p.pos) + tok;
    const uint32_t hd = p.head_dim;
    const uint32_t half_hd = hd >> 1;
    const bool is_q = (head_global < p.n_q_heads);
    const uint32_t h = is_q ? head_global : (head_global - p.n_q_heads);

    float* q_tok = q + size_t(tok) * (p.n_q_heads * hd);
    float* k_tok = k + size_t(tok) * (p.n_kv_heads * hd);
    const float* v_tok = v + size_t(tok) * (p.n_kv_heads * hd);

    float* vec = is_q ? (q_tok + h * hd) : (k_tok + h * hd);
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const float* nw = is_q ? q_norm : k_norm;

    float inv_rms = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 32u) {
            float x = vec[i];
            ss = fmaf(x, x, ss);
        }
        inv_rms = rsqrtf(warp_sum(ss) / float(hd) + p.eps);
    }

    const float* cos_row = rope_cos + size_t(tok_pos) * half_hd;
    const float* sin_row = rope_sin + size_t(tok_pos) * half_hd;
    size_t kv_base = size_t(tok_pos) * (p.n_kv_heads * hd) + h * hd;

    for (uint32_t j = lane; j < half_hd; j += 32u) {
        float x0 = vec[j];
        float x1 = vec[j + half_hd];
        if (do_norm) {
            x0 = x0 * inv_rms * nw[j];
            x1 = x1 * inv_rms * nw[j + half_hd];
        }
        float c = cos_row[j];
        float s = sin_row[j];
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        if (is_q) {
            vec[j] = r0;
            vec[j + half_hd] = r1;
        } else {
            k_cache[kv_base + j] = __float2half(r0);
            k_cache[kv_base + j + half_hd] = __float2half(r1);
            v_cache[kv_base + j] = __float2half(v_tok[h * hd + j]);
            v_cache[kv_base + j + half_hd] = __float2half(v_tok[h * hd + j + half_hd]);
        }
    }
}

__global__ void twindragon_qk_norm_full_rope_kv_write(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const uint32_t* __restrict__ d_pos,
    QkRopeKvParams p
) {
    const bool is_q = (blockIdx.x == 0u);
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok_pos = (d_pos ? d_pos[0] : p.pos) + tok;
    const uint32_t hd = p.head_dim;
    const uint32_t half_hd = hd >> 1;
    const uint32_t n_heads = is_q ? p.n_q_heads : p.n_kv_heads;
    const uint32_t total_dim = n_heads * hd;
    const uint32_t half_total = n_heads * half_hd;

    float* vec = is_q
        ? (q + size_t(tok) * (p.n_q_heads * hd))
        : (k + size_t(tok) * (p.n_kv_heads * hd));
    const float* v_tok = v + size_t(tok) * (p.n_kv_heads * hd);
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float sg_sums[8];
    float inv_rms = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < total_dim; i += 256u) {
            float val = vec[i];
            ss = fmaf(val, val, ss);
        }
        ss = warp_sum(ss);
        if (lane == 0u) sg_sums[sg_id] = ss;
        __syncthreads();
        if (sg_id == 0u) {
            float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
            float total = warp_sum(val);
            if (lane == 0u) sg_sums[0] = rsqrtf(total / float(total_dim) + p.eps);
        }
        __syncthreads();
        inv_rms = sg_sums[0];
    }

    const float* cos_row = rope_cos + size_t(tok_pos) * half_hd;
    const float* sin_row = rope_sin + size_t(tok_pos) * half_hd;
    const size_t kv_tok_base = size_t(tok_pos) * (p.n_kv_heads * hd);

    for (uint32_t p_idx = tid; p_idx < half_total; p_idx += 256u) {
        uint32_t h = p_idx / half_hd;
        uint32_t j = p_idx - h * half_hd;
        uint32_t idx0 = h * hd + j;
        uint32_t idx1 = idx0 + half_hd;
        float x0 = vec[idx0];
        float x1 = vec[idx1];
        if (do_norm) {
            x0 = x0 * inv_rms * nw[idx0];
            x1 = x1 * inv_rms * nw[idx1];
        }
        float c = cos_row[j];
        float s = sin_row[j];
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        if (is_q) {
            vec[idx0] = r0;
            vec[idx1] = r1;
        } else {
            k_cache[kv_tok_base + idx0] = __float2half(r0);
            k_cache[kv_tok_base + idx1] = __float2half(r1);
            v_cache[kv_tok_base + idx0] = __float2half(v_tok[idx0]);
            v_cache[kv_tok_base + idx1] = __float2half(v_tok[idx1]);
        }
    }
}

__global__ void twindragon_qk_norm_rope_kv_write_slots(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    QkRopeKvParams p
) {
    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = p.n_q_heads + p.n_kv_heads;
    if (head_global >= total_heads) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t sp      = p.pos;
    const uint32_t kv_pos  = (sp > 0u && tok_pos >= sp)
        ? (sp + d_slots[tok] * slot_stride + (tok_pos - sp))
        : (d_slots[tok] * slot_stride + tok_pos);
    const uint32_t hd = p.head_dim;
    const uint32_t half_hd = hd >> 1;
    const bool is_q = (head_global < p.n_q_heads);
    const uint32_t h = is_q ? head_global : (head_global - p.n_q_heads);

    float* q_tok = q + size_t(tok) * (p.n_q_heads * hd);
    float* k_tok = k + size_t(tok) * (p.n_kv_heads * hd);
    const float* v_tok = v + size_t(tok) * (p.n_kv_heads * hd);

    float* vec = is_q ? (q_tok + h * hd) : (k_tok + h * hd);
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const float* nw = is_q ? q_norm : k_norm;

    float inv_rms = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 32u) {
            float x = vec[i];
            ss = fmaf(x, x, ss);
        }
        inv_rms = rsqrtf(warp_sum(ss) / float(hd) + p.eps);
    }

    const float* cos_row = rope_cos + size_t(tok_pos) * half_hd;
    const float* sin_row = rope_sin + size_t(tok_pos) * half_hd;
    size_t kv_base = size_t(kv_pos) * (p.n_kv_heads * hd) + h * hd;

    for (uint32_t j = lane; j < half_hd; j += 32u) {
        float x0 = vec[j];
        float x1 = vec[j + half_hd];
        if (do_norm) {
            x0 = x0 * inv_rms * nw[j];
            x1 = x1 * inv_rms * nw[j + half_hd];
        }
        float c = cos_row[j];
        float s = sin_row[j];
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        if (is_q) {
            vec[j] = r0;
            vec[j + half_hd] = r1;
        } else {
            k_cache[kv_base + j] = __float2half(r0);
            k_cache[kv_base + j + half_hd] = __float2half(r1);
            v_cache[kv_base + j] = __float2half(v_tok[h * hd + j]);
            v_cache[kv_base + j + half_hd] = __float2half(v_tok[h * hd + j + half_hd]);
        }
    }
}

__global__ void twindragon_qk_norm_full_rope_kv_write_slots(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    QkRopeKvParams p
) {
    const bool is_q = (blockIdx.x == 0u);
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t sp      = p.pos;
    const uint32_t kv_pos  = (sp > 0u && tok_pos >= sp)
        ? (sp + d_slots[tok] * slot_stride + (tok_pos - sp))
        : (d_slots[tok] * slot_stride + tok_pos);
    const uint32_t hd = p.head_dim;
    const uint32_t half_hd = hd >> 1;
    const uint32_t n_heads = is_q ? p.n_q_heads : p.n_kv_heads;
    const uint32_t total_dim = n_heads * hd;
    const uint32_t half_total = n_heads * half_hd;

    float* vec = is_q
        ? (q + size_t(tok) * (p.n_q_heads * hd))
        : (k + size_t(tok) * (p.n_kv_heads * hd));
    const float* v_tok = v + size_t(tok) * (p.n_kv_heads * hd);
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float sg_sums[8];
    float inv_rms = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < total_dim; i += 256u) {
            float val = vec[i];
            ss = fmaf(val, val, ss);
        }
        ss = warp_sum(ss);
        if (lane == 0u) sg_sums[sg_id] = ss;
        __syncthreads();
        if (sg_id == 0u) {
            float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
            float total = warp_sum(val);
            if (lane == 0u) sg_sums[0] = rsqrtf(total / float(total_dim) + p.eps);
        }
        __syncthreads();
        inv_rms = sg_sums[0];
    }

    const float* cos_row = rope_cos + size_t(tok_pos) * half_hd;
    const float* sin_row = rope_sin + size_t(tok_pos) * half_hd;
    const size_t kv_tok_base = size_t(kv_pos) * (p.n_kv_heads * hd);

    for (uint32_t p_idx = tid; p_idx < half_total; p_idx += 256u) {
        uint32_t h = p_idx / half_hd;
        uint32_t j = p_idx - h * half_hd;
        uint32_t idx0 = h * hd + j;
        uint32_t idx1 = idx0 + half_hd;
        float x0 = vec[idx0];
        float x1 = vec[idx1];
        if (do_norm) {
            x0 = x0 * inv_rms * nw[idx0];
            x1 = x1 * inv_rms * nw[idx1];
        }
        float c = cos_row[j];
        float s = sin_row[j];
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        if (is_q) {
            vec[idx0] = r0;
            vec[idx1] = r1;
        } else {
            k_cache[kv_tok_base + idx0] = __float2half(r0);
            k_cache[kv_tok_base + idx1] = __float2half(r1);
            v_cache[kv_tok_base + idx0] = __float2half(v_tok[idx0]);
            v_cache[kv_tok_base + idx1] = __float2half(v_tok[idx1]);
        }
    }
}

// =============================================================================
// 5. GQA Flash-Decoding Attention + Fused RHT-64 + Quantization
// =============================================================================

__global__ void twindragon_gqa_rht64_quant_x_hd128(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    GqaFusedQuantParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t n_sg = blockDim.x >> 5;
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t tok_pos = (d_pos ? d_pos[0] : p.pos) + tok;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim = p.n_q_heads * 128u;
    const uint32_t kv_dim = p.n_kv_heads * 128u;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half* k_base = k_cache + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + kv_head * 128u + lane * 4u;

    for (uint32_t t = sg_id; t <= tok_pos; t += n_sg) {
        size_t off = size_t(t) * kv_dim;
        float4 k4 = load_half4_as_f4(k_base + off);
        float score = warp_sum(dot4(q4, k4)) * p.inv_sqrt_hd;

        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float beta  = expf(score - m_new);
        float4 v4 = load_half4_as_f4(v_base + off);
        o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
        o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
        o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
        o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }

    float4 v;
    if (n_sg > 1u) {
        __shared__ float  s_m[16];
        __shared__ float  s_l[16];
        __shared__ float4 s_o[16][32];
        if (lane == 0u) {
            s_m[sg_id] = m_run;
            s_l[sg_id] = l_run;
        }
        s_o[sg_id][lane] = o_run;
        __syncthreads();

        if (sg_id != 0u) return;

        float m_all = s_m[0];
        for (uint32_t s = 1u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) {
                float c = expf(s_m[s] - m_all);
                float4 os = s_o[s][lane];
                o_all.x = fmaf(os.x, c, o_all.x);
                o_all.y = fmaf(os.y, c, o_all.y);
                o_all.z = fmaf(os.z, c, o_all.z);
                o_all.w = fmaf(os.w, c, o_all.w);
                l_all = fmaf(s_l[s], c, l_all);
            }
        }
        float inv_l = 1.0f / l_all;
        v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    } else {
        float inv_l = 1.0f / l_run;
        v = make_float4(o_run.x * inv_l, o_run.y * inv_l, o_run.z * inv_l, o_run.w * inv_l);
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

__global__ void twindragon_gqa_fused_qk_rope_rht64_quant_hd128(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    GqaFusedQkRopeParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t n_sg = blockDim.x >> 5;
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t tok_pos = d_pos ? d_pos[0] : p.pos;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t kv_dim = p.n_kv_heads * 128u;
    const uint32_t lane_half = lane & 15u;

    // 1. Per-head Q-norm + RoPE in registers via warp shuffle (zero shared mem!)
    float4 q4 = *reinterpret_cast<const float4*>(q + head * 128u + lane * 4u);
    if (p.has_q_norm != 0u) {
        float inv_rms = rsqrtf(warp_sum(dot4(q4, q4)) * (1.0f / 128.0f) + p.eps);
        float4 nw = *reinterpret_cast<const float4*>(q_norm + lane * 4u);
        q4.x = q4.x * inv_rms * nw.x;
        q4.y = q4.y * inv_rms * nw.y;
        q4.z = q4.z * inv_rms * nw.z;
        q4.w = q4.w * inv_rms * nw.w;
    }
    const float4 c4 = *reinterpret_cast<const float4*>(rope_cos + size_t(tok_pos) * 64u + lane_half * 4u);
    const float4 s4 = *reinterpret_cast<const float4*>(rope_sin + size_t(tok_pos) * 64u + lane_half * 4u);
    {
        float4 qp = warp_shfl_xor_f4(q4, 16);
        if (lane < 16u) {
            q4 = make_float4(q4.x * c4.x - qp.x * s4.x, q4.y * c4.y - qp.y * s4.y, q4.z * c4.z - qp.z * s4.z, q4.w * c4.w - qp.w * s4.w);
        } else {
            q4 = make_float4(q4.x * c4.x + qp.x * s4.x, q4.y * c4.y + qp.y * s4.y, q4.z * c4.z + qp.z * s4.z, q4.w * c4.w + qp.w * s4.w);
        }
    }

    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half* k_base = k_cache + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + kv_head * 128u + lane * 4u;

    // 2. Historical tokens [0 .. tok_pos - 1] from KV cache
    for (uint32_t t = sg_id; t < tok_pos; t += n_sg) {
        size_t off = size_t(t) * kv_dim;
        float4 k4 = load_half4_as_f4(k_base + off);
        float score = warp_sum(dot4(q4, k4)) * p.inv_sqrt_hd;

        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float beta  = expf(score - m_new);
        float4 v4 = load_half4_as_f4(v_base + off);
        o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
        o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
        o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
        o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }

    // 3. Current token t == tok_pos: inline K-norm + RoPE + KV cache write + attention step
    if (sg_id == (tok_pos % n_sg)) {
        float4 k4 = *reinterpret_cast<const float4*>(k + kv_head * 128u + lane * 4u);
        float4 v4 = *reinterpret_cast<const float4*>(v + kv_head * 128u + lane * 4u);
        if (p.has_k_norm != 0u) {
            float k_inv = rsqrtf(warp_sum(dot4(k4, k4)) * (1.0f / 128.0f) + p.eps);
            float4 knw = *reinterpret_cast<const float4*>(k_norm + lane * 4u);
            k4.x = k4.x * k_inv * knw.x;
            k4.y = k4.y * k_inv * knw.y;
            k4.z = k4.z * k_inv * knw.z;
            k4.w = k4.w * k_inv * knw.w;
        }
        {
            float4 kp = warp_shfl_xor_f4(k4, 16);
            if (lane < 16u) {
                k4 = make_float4(k4.x * c4.x - kp.x * s4.x, k4.y * c4.y - kp.y * s4.y, k4.z * c4.z - kp.z * s4.z, k4.w * c4.w - kp.w * s4.w);
            } else {
                k4 = make_float4(k4.x * c4.x + kp.x * s4.x, k4.y * c4.y + kp.y * s4.y, k4.z * c4.z + kp.z * s4.z, k4.w * c4.w + kp.w * s4.w);
            }
        }
        __half2 kh0 = __floats2half2_rn(k4.x, k4.y);
        __half2 kh1 = __floats2half2_rn(k4.z, k4.w);
        __half2 vh0 = __floats2half2_rn(v4.x, v4.y);
        __half2 vh1 = __floats2half2_rn(v4.z, v4.w);
        if ((head % gqa_group) == 0u) {
            size_t kv_off = size_t(tok_pos) * kv_dim + kv_head * 128u + lane * 4u;
            uint2 kp_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&kh0), *reinterpret_cast<const uint32_t*>(&kh1));
            uint2 vp_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&vh0), *reinterpret_cast<const uint32_t*>(&vh1));
            *reinterpret_cast<uint2*>(k_cache + kv_off) = kp_u2;
            *reinterpret_cast<uint2*>(v_cache + kv_off) = vp_u2;
        }
        float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
        float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
        float4 k4_h = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        float4 v4_h = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        float score = warp_sum(dot4(q4, k4_h)) * p.inv_sqrt_hd;
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float beta  = expf(score - m_new);
        o_run.x = fmaf(o_run.x, alpha, v4_h.x * beta);
        o_run.y = fmaf(o_run.y, alpha, v4_h.y * beta);
        o_run.z = fmaf(o_run.z, alpha, v4_h.z * beta);
        o_run.w = fmaf(o_run.w, alpha, v4_h.w * beta);
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }

    float4 vo;
    if (n_sg > 1u) {
        __shared__ float  s_m[16];
        __shared__ float  s_l[16];
        __shared__ float4 s_o[16][32];
        if (lane == 0u) {
            s_m[sg_id] = m_run;
            s_l[sg_id] = l_run;
        }
        s_o[sg_id][lane] = o_run;
        __syncthreads();

        if (sg_id != 0u) return;

        float m_all = -1e38f;
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) {
                float c = expf(s_m[s] - m_all);
                float4 os = s_o[s][lane];
                o_all.x = fmaf(os.x, c, o_all.x);
                o_all.y = fmaf(os.y, c, o_all.y);
                o_all.z = fmaf(os.z, c, o_all.z);
                o_all.w = fmaf(os.w, c, o_all.w);
                l_all = fmaf(s_l[s], c, l_all);
            }
        }
        float inv_l = 1.0f / l_all;
        vo = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    } else {
        float inv_l = 1.0f / l_run;
        vo = make_float4(o_run.x * inv_l, o_run.y * inv_l, o_run.z * inv_l, o_run.w * inv_l);
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        vo.x *= float(sg.x); vo.y *= float(sg.y); vo.z *= float(sg.z); vo.w *= float(sg.w);
        vo = make_float4(vo.x + vo.y, vo.x - vo.y, vo.z + vo.w, vo.z - vo.w);
        vo = make_float4(vo.x + vo.z, vo.y + vo.w, vo.x - vo.z, vo.y - vo.w);
        float4 p4 = warp_shfl_xor_f4(vo, 1);
        vo = ((lane & 1u) == 0u) ? make_float4(vo.x + p4.x, vo.y + p4.y, vo.z + p4.z, vo.w + p4.w)
                                 : make_float4(p4.x - vo.x, p4.y - vo.y, p4.z - vo.z, p4.w - vo.w);
        float4 p8 = warp_shfl_xor_f4(vo, 2);
        vo = ((lane & 2u) == 0u) ? make_float4(vo.x + p8.x, vo.y + p8.y, vo.z + p8.z, vo.w + p8.w)
                                 : make_float4(p8.x - vo.x, p8.y - vo.y, p8.z - vo.z, p8.w - vo.w);
        float4 p16 = warp_shfl_xor_f4(vo, 4);
        vo = ((lane & 4u) == 0u) ? make_float4(vo.x + p16.x, vo.y + p16.y, vo.z + p16.z, vo.w + p16.w)
                                 : make_float4(p16.x - vo.x, p16.y - vo.y, p16.z - vo.z, p16.w - vo.w);
        float4 p32 = warp_shfl_xor_f4(vo, 8);
        vo = ((lane & 8u) == 0u) ? make_float4(vo.x + p32.x, vo.y + p32.y, vo.z + p32.z, vo.w + p32.w)
                                 : make_float4(p32.x - vo.x, p32.y - vo.y, p32.z - vo.z, p32.w - vo.w);
        vo.x *= 0.125f; vo.y *= 0.125f; vo.z *= 0.125f; vo.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(vo.x), fabsf(vo.y)), fmaxf(fabsf(vo.z), fabsf(vo.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(vo.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(vo.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(vo.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(vo.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + head * 128u + lane * 4u) = q4_out;
}


__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans_f16(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_ptr;
#endif
}

// =============================================================================
// 5B. Tensor Core FlashAttention-2 Causal Prefill (hd=128, B_r=64, B_c=32)
//     Uses mma.sync.aligned.m16n8k16 + ldmatrix.x2.trans (zero scalar V transpose,
//     4x fewer Q smem loads, zero-s_P register identity, fused RHT-64 + INT8 quant!)
// =============================================================================
union FlashAttn128Smem {
    struct {
        __half Q[64][136];   // 17,408 B (B_r = 64 = 4 warps x 16 Q rows -> high SM occupancy!)
        __half K[32][136];   //  8,704 B
        __half V[32][136];   //  8,704 B  (total 34,816 B static smem)
    } qkv;
    struct {
        float O[64][128];    // 32,768 B
        float m[64];         //    256 B
        float l[64];         //    256 B  (total 33,280 B)
    } out;
    float O[64][128];        // 32,768 B  (single-pass epilogue!)
};

__global__ void twindragon_flash_attn_prefill_hd128(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    GqaFlashPrefillParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t head   = blockIdx.x;
    const uint32_t q_base = blockIdx.y * 64u;
    if (q_base >= p.batch) return;

    const uint32_t tid   = threadIdx.x; // 128 threads = 4 warps (16 Q rows/warp = 64 Q rows)
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2;   // 0..7
    const uint32_t c4    = lane & 3u;   // 0..3

    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head   = head / gqa_group;
    const uint32_t q_dim     = p.n_q_heads * 128u;
    const uint32_t kv_dim    = p.n_kv_heads * 128u;

    __shared__ FlashAttn128Smem smem;

    // 1. Cooperative load Q[q_base .. q_base+63][0..127] (128 threads -> 2 threads/row)
    {
        const uint32_t ql      = tid >> 1;         // 0..63
        const uint32_t d_chunk = (tid & 1u) * 64u; // 0 or 64
        const uint32_t tok     = q_base + ql;
        __half2* dst = reinterpret_cast<__half2*>(&smem.qkv.Q[ql][d_chunk]);
        if (tok < p.batch) {
            const float4* src = reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + d_chunk);
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                float4 v = src[i];
                dst[i * 2u + 0u] = __floats2half2_rn(v.x, v.y);
                dst[i * 2u + 1u] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            __half2 z = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) dst[i] = z;
        }
    }
    __syncthreads();

    const uint32_t qr0 = sg_id * 16u + grp;
    const uint32_t qr8 = qr0 + 8u;
    const uint32_t q_tok0 = q_base + qr0;
    const uint32_t q_tok8 = q_base + qr8;
    const uint32_t q_pos0 = p.start_pos + q_tok0;
    const uint32_t q_pos8 = p.start_pos + q_tok8;
    const uint32_t q_blk_max_tok = (q_base + 63u < p.batch) ? (q_base + 63u) : (p.batch - 1u);
    const uint32_t kv_total = p.start_pos + q_blk_max_tok + 1u;

    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;

    float m_run0 = -1e38f, m_run8 = -1e38f;
    float l_run0 = 0.0f,   l_run8 = 0.0f;
    float o_d0[16], o_d1[16], o_d2[16], o_d3[16];
    #pragma unroll
    for (uint32_t di = 0u; di < 16u; ++di) {
        o_d0[di] = 0.0f; o_d1[di] = 0.0f; o_d2[di] = 0.0f; o_d3[di] = 0.0f;
    }

    const uint32_t t_load  = tid >> 2;         // 0..31 (4 threads per KV token -> 4 uint4s/thread)
    const uint32_t d_chunk = (tid & 3u) * 32u; // 0, 32, 64, 96
    const uint32_t ldm_row = lane & 15u;       // 0..15 for ldmatrix.x2.trans

    for (uint32_t kv_base = 0u; kv_base < kv_total; kv_base += 32u) {
        // 2. Cooperative 128-bit load K[32][128] & V[32][128]
        uint32_t kv_pos = kv_base + t_load;
        uint4* k_dst = reinterpret_cast<uint4*>(&smem.qkv.K[t_load][d_chunk]);
        uint4* v_dst = reinterpret_cast<uint4*>(&smem.qkv.V[t_load][d_chunk]);
        if (kv_pos < kv_total) {
            size_t kv_off = size_t(kv_pos) * kv_dim + kv_head * 128u + d_chunk;
            const uint4* k_src = reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint4* v_src = reinterpret_cast<const uint4*>(v_cache + kv_off);
            k_dst[0] = k_src[0]; k_dst[1] = k_src[1]; k_dst[2] = k_src[2]; k_dst[3] = k_src[3];
            v_dst[0] = v_src[0]; v_dst[1] = v_src[1]; v_dst[2] = v_src[2]; v_dst[3] = v_src[3];
        } else {
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            k_dst[0] = z4; k_dst[1] = z4; k_dst[2] = z4; k_dst[3] = z4;
            v_dst[0] = z4; v_dst[1] = z4; v_dst[2] = z4; v_dst[3] = z4;
        }
        __syncthreads();

        // 3. S = Q * K^T with k_off OUTSIDE j (loads Q 1x instead of 4x!)
        float sd[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint32_t k_off = 0u; k_off < 128u; k_off += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr0][k_off + c4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr8][k_off + c4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr0][k_off + c4 * 2u + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr8][k_off + c4 * 2u + 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t kn = j * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.qkv.K[kn][k_off + c4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.qkv.K[kn][k_off + c4 * 2u + 8u]);
                mma_f16_m16n8k16(sd[j][0], sd[j][1], sd[j][2], sd[j][3], a0, a1, a2, a3, b0, b1);
            }
        }
        float sc0[8], sc8[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t kp_a = kv_base + j * 8u + c4 * 2u;
            uint32_t kp_b = kp_a + 1u;
            sc0[j * 2u + 0u] = (kp_a <= q_pos0 && q_tok0 < p.batch) ? (sd[j][0] * scale_log2e) : -1e38f;
            sc0[j * 2u + 1u] = (kp_b <= q_pos0 && q_tok0 < p.batch) ? (sd[j][1] * scale_log2e) : -1e38f;
            sc8[j * 2u + 0u] = (kp_a <= q_pos8 && q_tok8 < p.batch) ? (sd[j][2] * scale_log2e) : -1e38f;
            sc8[j * 2u + 1u] = (kp_b <= q_pos8 && q_tok8 < p.batch) ? (sd[j][3] * scale_log2e) : -1e38f;
        }

        // 4. Online Softmax in registers (zero smem, 2 shuffles across c4=0..3)
        float mt0 = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                          fmaxf(fmaxf(sc0[4], sc0[5]), fmaxf(sc0[6], sc0[7])));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

        float mt8 = fmaxf(fmaxf(fmaxf(sc8[0], sc8[1]), fmaxf(sc8[2], sc8[3])),
                          fmaxf(fmaxf(sc8[4], sc8[5]), fmaxf(sc8[6], sc8[7])));
        mt8 = fmaxf(mt8, __shfl_xor_sync(0xFFFFFFFFu, mt8, 1));
        mt8 = fmaxf(mt8, __shfl_xor_sync(0xFFFFFFFFu, mt8, 2));

        float m_new0 = fmaxf(m_run0, mt0);
        float m_new8 = fmaxf(m_run8, mt8);
        float alpha0 = (l_run0 > 0.0f) ? fast_exp2f(m_run0 - m_new0) : 0.0f;
        float alpha8 = (l_run8 > 0.0f) ? fast_exp2f(m_run8 - m_new8) : 0.0f;

        #pragma unroll
        for (uint32_t di = 0u; di < 16u; ++di) {
            o_d0[di] *= alpha0;
            o_d1[di] *= alpha0;
            o_d2[di] *= alpha8;
            o_d3[di] *= alpha8;
        }

        float p0[8], p8[8];
        float lt0 = 0.0f, lt8 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t kp_a = kv_base + j * 8u + c4 * 2u;
            uint32_t kp_b = kp_a + 1u;
            p0[j * 2u + 0u] = (kp_a <= q_pos0 && q_tok0 < p.batch) ? fast_exp2f(sc0[j * 2u + 0u] - m_new0) : 0.0f;
            p0[j * 2u + 1u] = (kp_b <= q_pos0 && q_tok0 < p.batch) ? fast_exp2f(sc0[j * 2u + 1u] - m_new0) : 0.0f;
            p8[j * 2u + 0u] = (kp_a <= q_pos8 && q_tok8 < p.batch) ? fast_exp2f(sc8[j * 2u + 0u] - m_new8) : 0.0f;
            p8[j * 2u + 1u] = (kp_b <= q_pos8 && q_tok8 < p.batch) ? fast_exp2f(sc8[j * 2u + 1u] - m_new8) : 0.0f;
            lt0 += p0[j * 2u + 0u] + p0[j * 2u + 1u];
            lt8 += p8[j * 2u + 0u] + p8[j * 2u + 1u];
        }
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        lt8 += __shfl_xor_sync(0xFFFFFFFFu, lt8, 1);
        lt8 += __shfl_xor_sync(0xFFFFFFFFu, lt8, 2);

        l_run0 = fmaf(l_run0, alpha0, lt0);
        l_run8 = fmaf(l_run8, alpha8, lt8);
        m_run0 = m_new0;
        m_run8 = m_new8;

        // 5. O += P * V via zero-s_P register identity + hardware ldmatrix.x2.trans
        __half2 h_p0_0 = __floats2half2_rn(p0[0], p0[1]);
        __half2 h_p8_0 = __floats2half2_rn(p8[0], p8[1]);
        __half2 h_p0_2 = __floats2half2_rn(p0[2], p0[3]);
        __half2 h_p8_2 = __floats2half2_rn(p8[2], p8[3]);
        uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&h_p0_0);
        uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&h_p8_0);
        uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&h_p0_2);
        uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&h_p8_2);

        __half2 h_p0_4 = __floats2half2_rn(p0[4], p0[5]);
        __half2 h_p8_4 = __floats2half2_rn(p8[4], p8[5]);
        __half2 h_p0_6 = __floats2half2_rn(p0[6], p0[7]);
        __half2 h_p8_6 = __floats2half2_rn(p8[6], p8[7]);
        uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&h_p0_4);
        uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&h_p8_4);
        uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&h_p0_6);
        uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&h_p8_6);

        #pragma unroll
        for (uint32_t di = 0u; di < 16u; ++di) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x2_trans_f16(b0_0, b1_0, &smem.qkv.V[ldm_row][di * 8u]);
            mma_f16_m16n8k16(o_d0[di], o_d1[di], o_d2[di], o_d3[di], pa0_0, pa1_0, pa2_0, pa3_0, b0_0, b1_0);

            ldmatrix_x2_trans_f16(b0_1, b1_1, &smem.qkv.V[16u + ldm_row][di * 8u]);
            mma_f16_m16n8k16(o_d0[di], o_d1[di], o_d2[di], o_d3[di], pa0_1, pa1_1, pa2_1, pa3_1, b0_1, b1_1);
        }
        __syncthreads();
    }

    // 6. Single-pass normalized O / l -> smem.O[64][128] -> fused RHT-64 + INT8 quant!
    const float inv_l0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
    const float inv_l8 = (l_run8 > 0.0f) ? (1.0f / l_run8) : 0.0f;
    #pragma unroll
    for (uint32_t di = 0u; di < 16u; ++di) {
        uint32_t dc = di * 8u + c4 * 2u;
        smem.O[qr0][dc + 0u] = o_d0[di] * inv_l0;
        smem.O[qr0][dc + 1u] = o_d1[di] * inv_l0;
        smem.O[qr8][dc + 0u] = o_d2[di] * inv_l8;
        smem.O[qr8][dc + 1u] = o_d3[di] * inv_l8;
    }
    __syncthreads();

    const char4 sg = (p.has_rht != 0u)
        ? *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u)
        : make_char4(1, 1, 1, 1);

    for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t ql_local = sg_id * 16u + r;
        uint32_t tok = q_base + ql_local;
        if (tok >= p.batch) break;
        float4 v = *reinterpret_cast<const float4*>(&smem.O[ql_local][lane * 4u]);
        if (p.has_rht != 0u) {
            v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
            v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
            v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
            float4 p4 = warp_shfl_xor_f4(v, 1);
            v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                    : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
            float4 p8 = warp_shfl_xor_f4(v, 2);
            v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                    : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
            float4 p16 = warp_shfl_xor_f4(v, 4);
            v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                    : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
            float4 p32 = warp_shfl_xor_f4(v, 8);
            v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                    : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
            v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
        }
        float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        float sc = td_warp128_group_scale(
            local_max, lane, head, p.group_elems, p.qmax,
            x_scales + size_t(tok) * p.num_groups, p.num_groups
        );
        char4 q4_out;
        if (sc > 1e-15f) {
            float inv_sc = 1.0f / sc;
            q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
            q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
            q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
            q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
        } else {
            q4_out = make_char4(0, 0, 0, 0);
        }
        *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)signs; (void)x_q8; (void)x_scales; (void)p;
#endif
}

__global__ void twindragon_gqa_grouped_splitk_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float4* __restrict__ part_o,
    const uint32_t* __restrict__ d_pos,
    GqaSplitKParams p
) {
    const uint32_t kv_head = blockIdx.x;
    const uint32_t split   = blockIdx.y;
    const uint32_t sg_id   = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t head = kv_head * gqa_group + sg_id;
    const uint32_t kv_dim = p.n_kv_heads * 128u;
    const uint32_t n_toks = (d_pos ? d_pos[0] : p.pos) + 1u;

    const uint32_t chunk = (n_toks + p.n_splits - 1u) / p.n_splits;
    const uint32_t t_start = split * chunk;
    const uint32_t t_end   = (t_start + chunk < n_toks) ? (t_start + chunk) : n_toks;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(head) * 128u + lane * 4u);
    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half* k_base = k_cache + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + kv_head * 128u + lane * 4u;

    if (gqa_group == 1u) {
        // Direct zero-smem, zero-barrier streaming Flash-Decoding for MHA (e.g. OLMoE 16Q/16KV)
        for (uint32_t t = t_start; t < t_end; ++t) {
            size_t off = size_t(t) * kv_dim;
            float4 k4 = load_half4_as_f4(k_base + off);
            float score = warp_sum(dot4(q4, k4)) * scale_log2e;
            float m_new = fmaxf(m_run, score);
            float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
            float beta  = fast_exp2f(score - m_new);
            float4 v4 = load_half4_as_f4(v_base + off);
            o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
            o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
            o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
            o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
            l_run = fmaf(l_run, alpha, beta);
            m_run = m_new;
        }
    } else {
        __shared__ uint64_t s_k[16][33]; // supports up to 16:1 GQA (e.g. Qwen3-235B 64Q/4KV)
        __shared__ uint64_t s_v[16][33];

        if (t_start < t_end) {
            uint32_t t_load = t_start + sg_id;
            if (t_load < t_end) {
                size_t off = size_t(t_load) * kv_dim;
                s_k[sg_id][lane] = *reinterpret_cast<const uint64_t*>(k_base + off);
                s_v[sg_id][lane] = *reinterpret_cast<const uint64_t*>(v_base + off);
            }
            __syncthreads();
        }

        for (uint32_t tb = t_start; tb < t_end; tb += gqa_group) {
            uint32_t tb_next = tb + gqa_group;
            uint64_t pref_k = 0ULL, pref_v = 0ULL;
            if (tb_next + sg_id < t_end) {
                size_t off = size_t(tb_next + sg_id) * kv_dim;
                pref_k = *reinterpret_cast<const uint64_t*>(k_base + off);
                pref_v = *reinterpret_cast<const uint64_t*>(v_base + off);
            }

            uint32_t cnt = (gqa_group < t_end - tb) ? gqa_group : (t_end - tb);
            float sc[16];
            float m_tile = -1e38f;
            for (uint32_t j = 0u; j < cnt; ++j) {
                float4 k4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_k[j][lane]));
                float s = warp_sum(dot4(q4, k4)) * scale_log2e;
                sc[j] = s;
                m_tile = fmaxf(m_tile, s);
            }
            float m_new = fmaxf(m_run, m_tile);
            float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
            o_run.x *= alpha; o_run.y *= alpha; o_run.z *= alpha; o_run.w *= alpha;
            l_run *= alpha;
            m_run = m_new;
            for (uint32_t j = 0u; j < cnt; ++j) {
                float beta = fast_exp2f(sc[j] - m_new);
                float4 v4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_v[j][lane]));
                o_run.x = fmaf(v4.x, beta, o_run.x);
                o_run.y = fmaf(v4.y, beta, o_run.y);
                o_run.z = fmaf(v4.z, beta, o_run.z);
                o_run.w = fmaf(v4.w, beta, o_run.w);
                l_run += beta;
            }
            __syncthreads();
            if (tb_next + sg_id < t_end) {
                s_k[sg_id][lane] = pref_k;
                s_v[sg_id][lane] = pref_v;
            }
            __syncthreads();
        }
    }

    const uint32_t slot = head * p.n_splits + split;
    if (lane == 0u) {
        part_m[slot] = m_run;
        part_l[slot] = l_run;
    }
    part_o[size_t(slot) * 32u + lane] = o_run;
}

__global__ void twindragon_gqa_grouped_splitk_s2(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float4* __restrict__ part_o,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    GqaSplitKParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t base_slot = head * p.n_splits;

    float m_all = -1e38f;
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        if (part_l[base_slot + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[base_slot + s]);
        }
    }
    float l_all = 0.0f;
    float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        float ls = part_l[base_slot + s];
        if (ls > 0.0f) {
            float c = fast_exp2f(part_m[base_slot + s] - m_all);
            float4 os = part_o[size_t(base_slot + s) * 32u + lane];
            o_all.x = fmaf(os.x, c, o_all.x);
            o_all.y = fmaf(os.y, c, o_all.y);
            o_all.z = fmaf(os.z, c, o_all.z);
            o_all.w = fmaf(os.w, c, o_all.w);
            l_all = fmaf(ls, c, l_all);
        }
    }
    float inv_l = 1.0f / l_all;
    float4 v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    if (p.kv_mode != 0u) {
        v = fwht64_in_warp(v, lane);
        float4 ks = kv_rht_signs(lane);
        v.x *= ks.x; v.y *= ks.y; v.z *= ks.z; v.w *= ks.w;
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + head * 128u + lane * 4u) = q4_out;
}

// =============================================================================
// Grouped-KV-Head Batched Decode Attention (hd == 128, FP16 KV, 2:1..16:1 GQA)
// Shares each K/V load across all gqa_group Q heads in shared memory (4x..16x
// KV HBM bandwidth reduction vs per-Q-head slots decode, plus optional Split-K).
// =============================================================================
__global__ void twindragon_gqa_grouped_slots_hd128(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaFusedQuantParams p
) {
    const uint32_t kv_head = blockIdx.x;
    const uint32_t tok     = blockIdx.y;
    const uint32_t sg_id   = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t head    = kv_head * gqa_group + sg_id;
    const uint32_t q_dim   = p.n_q_heads * 128u;
    const uint32_t kv_dim  = p.n_kv_heads * 128u;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t slot    = d_slots[tok];
    const uint32_t n_toks  = tok_pos + 1u;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t slot_off = size_t(slot) * size_t(slot_stride) * kv_dim;
    const __half* k_base = k_cache + slot_off + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + slot_off + kv_head * 128u + lane * 4u;

    __shared__ uint64_t s_k[16][33];
    __shared__ uint64_t s_v[16][33];

    if (n_toks > 0u) {
        if (sg_id < n_toks) {
            size_t off = size_t(sg_id) * kv_dim;
            s_k[sg_id][lane] = *reinterpret_cast<const uint64_t*>(k_base + off);
            s_v[sg_id][lane] = *reinterpret_cast<const uint64_t*>(v_base + off);
        }
        __syncthreads();
    }

    for (uint32_t tb = 0u; tb < n_toks; tb += gqa_group) {
        uint32_t tb_next = tb + gqa_group;
        uint64_t pref_k = 0ULL, pref_v = 0ULL;
        if (tb_next + sg_id < n_toks) {
            size_t off = size_t(tb_next + sg_id) * kv_dim;
            pref_k = *reinterpret_cast<const uint64_t*>(k_base + off);
            pref_v = *reinterpret_cast<const uint64_t*>(v_base + off);
        }
        uint32_t cnt = (gqa_group < n_toks - tb) ? gqa_group : (n_toks - tb);
        float sc[16];
        float m_tile = -1e38f;
        for (uint32_t j = 0u; j < cnt; ++j) {
            float4 k4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_k[j][lane]));
            float s = warp_sum(dot4(q4, k4)) * scale_log2e;
            sc[j] = s;
            m_tile = fmaxf(m_tile, s);
        }
        float m_new = fmaxf(m_run, m_tile);
        float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
        o_run.x *= alpha; o_run.y *= alpha; o_run.z *= alpha; o_run.w *= alpha;
        l_run *= alpha;
        m_run = m_new;
        for (uint32_t j = 0u; j < cnt; ++j) {
            float beta = fast_exp2f(sc[j] - m_new);
            float4 v4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_v[j][lane]));
            o_run.x = fmaf(v4.x, beta, o_run.x);
            o_run.y = fmaf(v4.y, beta, o_run.y);
            o_run.z = fmaf(v4.z, beta, o_run.z);
            o_run.w = fmaf(v4.w, beta, o_run.w);
            l_run += beta;
        }
        __syncthreads();
        if (tb_next + sg_id < n_toks) {
            s_k[sg_id][lane] = pref_k;
            s_v[sg_id][lane] = pref_v;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / l_run;
    float4 v = make_float4(o_run.x * inv_l, o_run.y * inv_l, o_run.z * inv_l, o_run.w * inv_l);
    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );
    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

__global__ void twindragon_gqa_grouped_slots_splitk_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float4* __restrict__ part_o,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaSplitKParams p
) {
    const uint32_t kv_head = blockIdx.x;
    const uint32_t tok     = blockIdx.y;
    const uint32_t split   = blockIdx.z;
    const uint32_t sg_id   = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t head    = kv_head * gqa_group + sg_id;
    const uint32_t q_dim   = p.n_q_heads * 128u;
    const uint32_t kv_dim  = p.n_kv_heads * 128u;
    const uint32_t n_toks  = d_pos[tok] + 1u;
    const uint32_t slot    = d_slots[tok];

    const uint32_t chunk   = (n_toks + p.n_splits - 1u) / p.n_splits;
    const uint32_t t_start = split * chunk;
    const uint32_t t_end   = (t_start + chunk < n_toks) ? (t_start + chunk) : n_toks;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t slot_off = size_t(slot) * size_t(slot_stride) * kv_dim;
    const __half* k_base = k_cache + slot_off + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + slot_off + kv_head * 128u + lane * 4u;

    __shared__ uint64_t s_k[16][33];
    __shared__ uint64_t s_v[16][33];

    if (t_start < t_end) {
        uint32_t t_load = t_start + sg_id;
        if (t_load < t_end) {
            size_t off = size_t(t_load) * kv_dim;
            s_k[sg_id][lane] = *reinterpret_cast<const uint64_t*>(k_base + off);
            s_v[sg_id][lane] = *reinterpret_cast<const uint64_t*>(v_base + off);
        }
        __syncthreads();
    }

    for (uint32_t tb = t_start; tb < t_end; tb += gqa_group) {
        uint32_t tb_next = tb + gqa_group;
        uint64_t pref_k = 0ULL, pref_v = 0ULL;
        if (tb_next + sg_id < t_end) {
            size_t off = size_t(tb_next + sg_id) * kv_dim;
            pref_k = *reinterpret_cast<const uint64_t*>(k_base + off);
            pref_v = *reinterpret_cast<const uint64_t*>(v_base + off);
        }
        uint32_t cnt = (gqa_group < t_end - tb) ? gqa_group : (t_end - tb);
        float sc[16];
        float m_tile = -1e38f;
        for (uint32_t j = 0u; j < cnt; ++j) {
            float4 k4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_k[j][lane]));
            float s = warp_sum(dot4(q4, k4)) * scale_log2e;
            sc[j] = s;
            m_tile = fmaxf(m_tile, s);
        }
        float m_new = fmaxf(m_run, m_tile);
        float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
        o_run.x *= alpha; o_run.y *= alpha; o_run.z *= alpha; o_run.w *= alpha;
        l_run *= alpha;
        m_run = m_new;
        for (uint32_t j = 0u; j < cnt; ++j) {
            float beta = fast_exp2f(sc[j] - m_new);
            float4 v4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_v[j][lane]));
            o_run.x = fmaf(v4.x, beta, o_run.x);
            o_run.y = fmaf(v4.y, beta, o_run.y);
            o_run.z = fmaf(v4.z, beta, o_run.z);
            o_run.w = fmaf(v4.w, beta, o_run.w);
            l_run += beta;
        }
        __syncthreads();
        if (tb_next + sg_id < t_end) {
            s_k[sg_id][lane] = pref_k;
            s_v[sg_id][lane] = pref_v;
        }
        __syncthreads();
    }

    const size_t out_slot = (size_t(tok) * p.n_q_heads + head) * p.n_splits + split;
    if (lane == 0u) {
        part_m[out_slot] = m_run;
        part_l[out_slot] = l_run;
    }
    part_o[out_slot * 32u + lane] = o_run;
}

__global__ void twindragon_gqa_grouped_slots_splitk_s2(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float4* __restrict__ part_o,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    GqaSplitKParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t q_dim = p.n_q_heads * 128u;
    const size_t base_slot = (size_t(tok) * p.n_q_heads + head) * p.n_splits;

    float m_all = -1e38f;
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        if (part_l[base_slot + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[base_slot + s]);
        }
    }
    float l_all = 0.0f;
    float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        float ls = part_l[base_slot + s];
        if (ls > 0.0f) {
            float c = fast_exp2f(part_m[base_slot + s] - m_all);
            float4 os = part_o[(base_slot + s) * 32u + lane];
            o_all.x = fmaf(os.x, c, o_all.x);
            o_all.y = fmaf(os.y, c, o_all.y);
            o_all.z = fmaf(os.z, c, o_all.z);
            o_all.w = fmaf(os.w, c, o_all.w);
            l_all = fmaf(ls, c, l_all);
        }
    }
    float inv_l = 1.0f / l_all;
    float4 v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );
    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

// =============================================================================
// 2-Level Cascade Attention for Shared Prefixes (hd == 128, FP16 KV, 1:1..16:1 GQA)
//   Stage 1 TC (Shared Prefix Tensor Core FlashAttention-2):
//     Folds M = batch * gqa_group queries sharing the same kv_head into 64x128 Q-tiles,
//     loads each 32x128 K/V tile ONCE per 64 queries, and runs Q@K^T & P@V on FP16
//     Tensor Cores (mma.sync.m16n8k16 + ldmatrix.x2.trans + zero-s_P register identity)!
//     Split-K across [0..P) saturates all 132 H200 SMs even at b=8.
//   Stage 2 (Suffix + Exact Merge): Merges prefix splits + attends each request's unique
//     suffix [P..tok_pos] at kv_pos = P + slot * slot_stride + (t - P) + fused RHT64+Q8!
// =============================================================================
__global__ void twindragon_gqa_cascade_prefix_tc_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float4* __restrict__ part_o,
    uint32_t batch,
    GqaSplitKParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t kv_head   = blockIdx.x;
    const uint32_t split     = blockIdx.y;
    const uint32_t q_base    = blockIdx.z * 64u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t m_total   = batch * gqa_group;
    if (q_base >= m_total) return;

    const uint32_t tid   = threadIdx.x; // 128 threads = 4 warps (16 Q rows/warp = 64 Q rows)
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2;   // 0..7
    const uint32_t c4    = lane & 3u;   // 0..3

    const uint32_t q_dim  = p.n_q_heads * 128u;
    const uint32_t kv_dim = p.n_kv_heads * 128u;
    const uint32_t P      = p.pos;

    const uint32_t chunk_raw = (P + p.n_splits - 1u) / p.n_splits;
    const uint32_t chunk     = (chunk_raw + 31u) & ~31u;
    const uint32_t t_start   = split * chunk;
    const uint32_t t_end     = (t_start < P) ? ((t_start + chunk < P) ? (t_start + chunk) : P) : t_start;

    __shared__ __align__(16) FlashAttn128Smem smem;

    // 1. Cooperative load Q[q_base .. q_base+63][0..127] (128 threads -> 2 threads/row)
    {
        const uint32_t ql      = tid >> 1;         // 0..63
        const uint32_t d_chunk = (tid & 1u) * 64u; // 0 or 64
        const uint32_t q_idx   = q_base + ql;
        __half2* dst = reinterpret_cast<__half2*>(&smem.qkv.Q[ql][d_chunk]);
        if (q_idx < m_total) {
            const uint32_t tok  = q_idx / gqa_group;
            const uint32_t head = kv_head * gqa_group + (q_idx % gqa_group);
            const float4* src = reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + d_chunk);
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                float4 v = src[i];
                dst[i * 2u + 0u] = __floats2half2_rn(v.x, v.y);
                dst[i * 2u + 1u] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            __half2 z = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) dst[i] = z;
        }
    }
    __syncthreads();

    const uint32_t qr0    = sg_id * 16u + grp;
    const uint32_t qr8    = qr0 + 8u;
    const uint32_t q_idx0 = q_base + qr0;
    const uint32_t q_idx8 = q_base + qr8;

    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;

    float m_run0 = -1e38f, m_run8 = -1e38f;
    float l_run0 = 0.0f,   l_run8 = 0.0f;
    float o_d0[16], o_d1[16], o_d2[16], o_d3[16];
    #pragma unroll
    for (uint32_t di = 0u; di < 16u; ++di) {
        o_d0[di] = 0.0f; o_d1[di] = 0.0f; o_d2[di] = 0.0f; o_d3[di] = 0.0f;
    }

    const uint32_t t_load  = tid >> 2;         // 0..31 (4 threads per KV token -> 4 uint4s/thread)
    const uint32_t d_chunk = (tid & 3u) * 32u; // 0, 32, 64, 96
    const uint32_t ldm_row = lane & 15u;       // 0..15 for ldmatrix.x2.trans

    for (uint32_t kv_base = t_start; kv_base < t_end; kv_base += 32u) {
        // 2. Cooperative 128-bit load K[32][128] & V[32][128]
        uint32_t kv_pos = kv_base + t_load;
        uint4* k_dst = reinterpret_cast<uint4*>(&smem.qkv.K[t_load][d_chunk]);
        uint4* v_dst = reinterpret_cast<uint4*>(&smem.qkv.V[t_load][d_chunk]);
        if (kv_pos < t_end) {
            size_t kv_off = size_t(kv_pos) * kv_dim + kv_head * 128u + d_chunk;
            const uint4* k_src = reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint4* v_src = reinterpret_cast<const uint4*>(v_cache + kv_off);
            k_dst[0] = k_src[0]; k_dst[1] = k_src[1]; k_dst[2] = k_src[2]; k_dst[3] = k_src[3];
            v_dst[0] = v_src[0]; v_dst[1] = v_src[1]; v_dst[2] = v_src[2]; v_dst[3] = v_src[3];
        } else {
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            k_dst[0] = z4; k_dst[1] = z4; k_dst[2] = z4; k_dst[3] = z4;
            v_dst[0] = z4; v_dst[1] = z4; v_dst[2] = z4; v_dst[3] = z4;
        }
        __syncthreads();

        // 3. S = Q * K^T on FP16 Tensor Cores (k_off outside j -> loads Q 1x instead of 4x)
        float sd[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint32_t k_off = 0u; k_off < 128u; k_off += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr0][k_off + c4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr8][k_off + c4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr0][k_off + c4 * 2u + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.qkv.Q[qr8][k_off + c4 * 2u + 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t kn = j * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.qkv.K[kn][k_off + c4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.qkv.K[kn][k_off + c4 * 2u + 8u]);
                mma_f16_m16n8k16(sd[j][0], sd[j][1], sd[j][2], sd[j][3], a0, a1, a2, a3, b0, b1);
            }
        }

        float sc0[8], sc8[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t kp_a = kv_base + j * 8u + c4 * 2u;
            uint32_t kp_b = kp_a + 1u;
            sc0[j * 2u + 0u] = (kp_a < t_end && q_idx0 < m_total) ? (sd[j][0] * scale_log2e) : -1e38f;
            sc0[j * 2u + 1u] = (kp_b < t_end && q_idx0 < m_total) ? (sd[j][1] * scale_log2e) : -1e38f;
            sc8[j * 2u + 0u] = (kp_a < t_end && q_idx8 < m_total) ? (sd[j][2] * scale_log2e) : -1e38f;
            sc8[j * 2u + 1u] = (kp_b < t_end && q_idx8 < m_total) ? (sd[j][3] * scale_log2e) : -1e38f;
        }

        // 4. Online Softmax in registers
        float mt0 = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                          fmaxf(fmaxf(sc0[4], sc0[5]), fmaxf(sc0[6], sc0[7])));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

        float mt8 = fmaxf(fmaxf(fmaxf(sc8[0], sc8[1]), fmaxf(sc8[2], sc8[3])),
                          fmaxf(fmaxf(sc8[4], sc8[5]), fmaxf(sc8[6], sc8[7])));
        mt8 = fmaxf(mt8, __shfl_xor_sync(0xFFFFFFFFu, mt8, 1));
        mt8 = fmaxf(mt8, __shfl_xor_sync(0xFFFFFFFFu, mt8, 2));

        float m_new0 = fmaxf(m_run0, mt0);
        float m_new8 = fmaxf(m_run8, mt8);
        float alpha0 = (l_run0 > 0.0f) ? fast_exp2f(m_run0 - m_new0) : 0.0f;
        float alpha8 = (l_run8 > 0.0f) ? fast_exp2f(m_run8 - m_new8) : 0.0f;

        #pragma unroll
        for (uint32_t di = 0u; di < 16u; ++di) {
            o_d0[di] *= alpha0;
            o_d1[di] *= alpha0;
            o_d2[di] *= alpha8;
            o_d3[di] *= alpha8;
        }

        float p0[8], p8[8];
        float lt0 = 0.0f, lt8 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t kp_a = kv_base + j * 8u + c4 * 2u;
            uint32_t kp_b = kp_a + 1u;
            p0[j * 2u + 0u] = (kp_a < t_end && q_idx0 < m_total) ? fast_exp2f(sc0[j * 2u + 0u] - m_new0) : 0.0f;
            p0[j * 2u + 1u] = (kp_b < t_end && q_idx0 < m_total) ? fast_exp2f(sc0[j * 2u + 1u] - m_new0) : 0.0f;
            p8[j * 2u + 0u] = (kp_a < t_end && q_idx8 < m_total) ? fast_exp2f(sc8[j * 2u + 0u] - m_new8) : 0.0f;
            p8[j * 2u + 1u] = (kp_b < t_end && q_idx8 < m_total) ? fast_exp2f(sc8[j * 2u + 1u] - m_new8) : 0.0f;
            lt0 += p0[j * 2u + 0u] + p0[j * 2u + 1u];
            lt8 += p8[j * 2u + 0u] + p8[j * 2u + 1u];
        }
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        lt8 += __shfl_xor_sync(0xFFFFFFFFu, lt8, 1);
        lt8 += __shfl_xor_sync(0xFFFFFFFFu, lt8, 2);

        l_run0 = fmaf(l_run0, alpha0, lt0);
        l_run8 = fmaf(l_run8, alpha8, lt8);
        m_run0 = m_new0;
        m_run8 = m_new8;

        // 5. O += P * V via zero-s_P register identity + hardware ldmatrix.x2.trans
        __half2 h_p0_0 = __floats2half2_rn(p0[0], p0[1]);
        __half2 h_p8_0 = __floats2half2_rn(p8[0], p8[1]);
        __half2 h_p0_2 = __floats2half2_rn(p0[2], p0[3]);
        __half2 h_p8_2 = __floats2half2_rn(p8[2], p8[3]);
        uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&h_p0_0);
        uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&h_p8_0);
        uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&h_p0_2);
        uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&h_p8_2);

        __half2 h_p0_4 = __floats2half2_rn(p0[4], p0[5]);
        __half2 h_p8_4 = __floats2half2_rn(p8[4], p8[5]);
        __half2 h_p0_6 = __floats2half2_rn(p0[6], p0[7]);
        __half2 h_p8_6 = __floats2half2_rn(p8[6], p8[7]);
        uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&h_p0_4);
        uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&h_p8_4);
        uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&h_p0_6);
        uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&h_p8_6);

        #pragma unroll
        for (uint32_t di = 0u; di < 16u; ++di) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x2_trans_f16(b0_0, b1_0, &smem.qkv.V[ldm_row][di * 8u]);
            mma_f16_m16n8k16(o_d0[di], o_d1[di], o_d2[di], o_d3[di], pa0_0, pa1_0, pa2_0, pa3_0, b0_0, b1_0);

            ldmatrix_x2_trans_f16(b0_1, b1_1, &smem.qkv.V[16u + ldm_row][di * 8u]);
            mma_f16_m16n8k16(o_d0[di], o_d1[di], o_d2[di], o_d3[di], pa0_1, pa1_1, pa2_1, pa3_1, b0_1, b1_1);
        }
        __syncthreads();
    }

    // 6. Store unnormalized partial (m, l, O) for Stage 2 exact suffix merge
    #pragma unroll
    for (uint32_t di = 0u; di < 16u; ++di) {
        uint32_t dc = di * 8u + c4 * 2u;
        smem.out.O[qr0][dc + 0u] = o_d0[di];
        smem.out.O[qr0][dc + 1u] = o_d1[di];
        smem.out.O[qr8][dc + 0u] = o_d2[di];
        smem.out.O[qr8][dc + 1u] = o_d3[di];
    }
    if (c4 == 0u) {
        smem.out.m[qr0] = m_run0;
        smem.out.l[qr0] = l_run0;
        smem.out.m[qr8] = m_run8;
        smem.out.l[qr8] = l_run8;
    }
    __syncthreads();

    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t ql_local = sg_id * 16u + r;
        const uint32_t q_idx    = q_base + ql_local;
        if (q_idx >= m_total) break;
        const uint32_t tok  = q_idx / gqa_group;
        const uint32_t head = kv_head * gqa_group + (q_idx % gqa_group);
        const size_t out_slot = (size_t(tok) * p.n_q_heads + head) * p.n_splits + split;
        if (lane == 0u) {
            part_m[out_slot] = smem.out.m[ql_local];
            part_l[out_slot] = smem.out.l[ql_local];
        }
        part_o[out_slot * 32u + lane] = *reinterpret_cast<const float4*>(&smem.out.O[ql_local][lane * 4u]);
    }
#endif
}

__global__ void twindragon_gqa_cascade_prefix_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float4* __restrict__ part_o,
    uint32_t batch,
    GqaSplitKParams p
) {
    const uint32_t kv_head  = blockIdx.x;
    const uint32_t split    = blockIdx.y;
    const uint32_t tok_base = blockIdx.z * 4u;
    if (tok_base >= batch) return;
    const uint32_t n_req    = (4u < batch - tok_base) ? 4u : (batch - tok_base);

    const uint32_t sg_id     = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t head      = kv_head * gqa_group + sg_id;
    const uint32_t q_dim     = p.n_q_heads * 128u;
    const uint32_t kv_dim    = p.n_kv_heads * 128u;
    const uint32_t P         = p.pos; // shared_prefix_len

    const uint32_t chunk   = (P + p.n_splits - 1u) / p.n_splits;
    const uint32_t t_start = split * chunk;
    const uint32_t t_end   = (t_start + chunk < P) ? (t_start + chunk) : P;

    float4 q4[4];
    float  m_run[4];
    float  l_run[4];
    float4 o_run[4];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (r < n_req) {
            q4[r] = *reinterpret_cast<const float4*>(q + size_t(tok_base + r) * q_dim + head * 128u + lane * 4u);
        } else {
            q4[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m_run[r] = -1e38f;
        l_run[r] = 0.0f;
        o_run[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
    const __half* k_base = k_cache + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + kv_head * 128u + lane * 4u;

    if (gqa_group == 1u) {
        for (uint32_t t = t_start; t < t_end; ++t) {
            size_t off = size_t(t) * kv_dim;
            float4 k4 = load_half4_as_f4(k_base + off);
            float4 v4 = load_half4_as_f4(v_base + off);
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < n_req) {
                    float score = warp_sum(dot4(q4[r], k4)) * scale_log2e;
                    float m_new = fmaxf(m_run[r], score);
                    float alpha = (l_run[r] > 0.0f) ? fast_exp2f(m_run[r] - m_new) : 0.0f;
                    float beta  = fast_exp2f(score - m_new);
                    o_run[r].x = fmaf(o_run[r].x, alpha, v4.x * beta);
                    o_run[r].y = fmaf(o_run[r].y, alpha, v4.y * beta);
                    o_run[r].z = fmaf(o_run[r].z, alpha, v4.z * beta);
                    o_run[r].w = fmaf(o_run[r].w, alpha, v4.w * beta);
                    l_run[r] = fmaf(l_run[r], alpha, beta);
                    m_run[r] = m_new;
                }
            }
        }
    } else {
        __shared__ uint64_t s_k[16][33];
        __shared__ uint64_t s_v[16][33];

        if (t_start < t_end) {
            uint32_t t_load = t_start + sg_id;
            if (t_load < t_end) {
                size_t off = size_t(t_load) * kv_dim;
                s_k[sg_id][lane] = *reinterpret_cast<const uint64_t*>(k_base + off);
                s_v[sg_id][lane] = *reinterpret_cast<const uint64_t*>(v_base + off);
            }
            __syncthreads();
        }

        for (uint32_t tb = t_start; tb < t_end; tb += gqa_group) {
            uint32_t tb_next = tb + gqa_group;
            uint64_t pref_k = 0ULL, pref_v = 0ULL;
            if (tb_next + sg_id < t_end) {
                size_t off = size_t(tb_next + sg_id) * kv_dim;
                pref_k = *reinterpret_cast<const uint64_t*>(k_base + off);
                pref_v = *reinterpret_cast<const uint64_t*>(v_base + off);
            }
            uint32_t cnt = (gqa_group < t_end - tb) ? gqa_group : (t_end - tb);
            for (uint32_t r = 0u; r < n_req; ++r) {
                float sc[16];
                float m_tile = -1e38f;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    float4 k4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_k[j][lane]));
                    float s = warp_sum(dot4(q4[r], k4)) * scale_log2e;
                    sc[j] = s;
                    m_tile = fmaxf(m_tile, s);
                }
                float m_new = fmaxf(m_run[r], m_tile);
                float alpha = (l_run[r] > 0.0f) ? fast_exp2f(m_run[r] - m_new) : 0.0f;
                o_run[r].x *= alpha; o_run[r].y *= alpha; o_run[r].z *= alpha; o_run[r].w *= alpha;
                l_run[r] *= alpha;
                m_run[r] = m_new;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    float beta = fast_exp2f(sc[j] - m_new);
                    float4 v4 = load_half4_as_f4(reinterpret_cast<const __half*>(&s_v[j][lane]));
                    o_run[r].x = fmaf(v4.x, beta, o_run[r].x);
                    o_run[r].y = fmaf(v4.y, beta, o_run[r].y);
                    o_run[r].z = fmaf(v4.z, beta, o_run[r].z);
                    o_run[r].w = fmaf(v4.w, beta, o_run[r].w);
                    l_run[r] += beta;
                }
            }
            __syncthreads();
            if (tb_next + sg_id < t_end) {
                s_k[sg_id][lane] = pref_k;
                s_v[sg_id][lane] = pref_v;
            }
            __syncthreads();
        }
    }

    for (uint32_t r = 0u; r < n_req; ++r) {
        const size_t out_slot = (size_t(tok_base + r) * p.n_q_heads + head) * p.n_splits + split;
        if (lane == 0u) {
            part_m[out_slot] = m_run[r];
            part_l[out_slot] = l_run[r];
        }
        part_o[out_slot * 32u + lane] = o_run[r];
    }
}

__global__ void twindragon_gqa_cascade_suffix_merge_s2(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float4* __restrict__ part_o,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaSplitKParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim  = p.n_q_heads * 128u;
    const uint32_t kv_dim = p.n_kv_heads * 128u;
    const uint32_t P      = p.pos;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t slot    = d_slots[tok];
    const size_t base_slot = (size_t(tok) * p.n_q_heads + head) * p.n_splits;

    // 1. Merge shared-prefix splits
    float m_all = -1e38f;
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        if (part_l[base_slot + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[base_slot + s]);
        }
    }
    float l_all = 0.0f;
    float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < p.n_splits; ++s) {
        float ls = part_l[base_slot + s];
        if (ls > 0.0f) {
            float c = fast_exp2f(part_m[base_slot + s] - m_all);
            float4 os = part_o[(base_slot + s) * 32u + lane];
            o_all.x = fmaf(os.x, c, o_all.x);
            o_all.y = fmaf(os.y, c, o_all.y);
            o_all.z = fmaf(os.z, c, o_all.z);
            o_all.w = fmaf(os.w, c, o_all.w);
            l_all = fmaf(ls, c, l_all);
        }
    }

    // 2. Attend unique suffix tokens [P..tok_pos] stored at P + slot * slot_stride + (t - P)
    if (tok_pos >= P) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
        const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
        const size_t suffix_base = (size_t(P) + size_t(slot) * size_t(slot_stride)) * kv_dim + kv_head * 128u + lane * 4u;
        const uint32_t suffix_cnt = tok_pos - P + 1u;
        for (uint32_t st = 0u; st < suffix_cnt; ++st) {
            size_t off = suffix_base + size_t(st) * kv_dim;
            float4 k4 = load_half4_as_f4(k_cache + off);
            float score = warp_sum(dot4(q4, k4)) * scale_log2e;
            float m_new = fmaxf(m_all, score);
            float alpha = (l_all > 0.0f) ? fast_exp2f(m_all - m_new) : 0.0f;
            float beta  = fast_exp2f(score - m_new);
            float4 v4 = load_half4_as_f4(v_cache + off);
            o_all.x = fmaf(o_all.x, alpha, v4.x * beta);
            o_all.y = fmaf(o_all.y, alpha, v4.y * beta);
            o_all.z = fmaf(o_all.z, alpha, v4.z * beta);
            o_all.w = fmaf(o_all.w, alpha, v4.w * beta);
            l_all = fmaf(l_all, alpha, beta);
            m_all = m_new;
        }
    }

    float inv_l = 1.0f / l_all;
    float4 v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );
    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

__global__ void twindragon_gqa_attention_f16(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const uint32_t* __restrict__ d_pos,
    GqaAttnParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t tok_pos = (d_pos ? d_pos[0] : p.pos) + tok;
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim = p.n_q_heads * hd;
    const uint32_t kv_dim = p.n_kv_heads * hd;

    const float* q_head = q + size_t(tok) * q_dim + head * hd;
    float* out_head = attn_out + size_t(tok) * q_dim + head * hd;

    float m_run = -1e38f;
    float l_run = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t n_iters = (hd + 31u) / 32u;

    for (uint32_t t = 0u; t <= tok_pos; ++t) {
        size_t off = size_t(t) * kv_dim + kv_head * hd;
        float partial = 0.0f;
        for (uint32_t k = 0u; k < n_iters; ++k) {
            uint32_t idx = k * 32u + lane;
            if (idx < hd) partial = fmaf(q_head[idx], __half2float(k_cache[off + idx]), partial);
        }
        float score = warp_sum(partial) * p.inv_sqrt_hd;
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float beta  = expf(score - m_new);
        for (uint32_t k = 0u; k < n_iters; ++k) {
            uint32_t idx = k * 32u + lane;
            if (idx < hd) o_reg[k] = fmaf(o_reg[k], alpha, __half2float(v_cache[off + idx]) * beta);
        }
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }
    float inv_l = 1.0f / l_run;
    for (uint32_t k = 0u; k < n_iters; ++k) {
        uint32_t idx = k * 32u + lane;
        if (idx < hd) out_head[idx] = o_reg[k] * inv_l;
    }
}

__global__ void twindragon_gqa_decode_slots_hd128(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaFusedQuantParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t n_sg = blockDim.x >> 5;
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t slot    = d_slots[tok];
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim = p.n_q_heads * 128u;
    const uint32_t kv_dim = p.n_kv_heads * 128u;
    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t slot_off = size_t(slot) * size_t(slot_stride) * kv_dim;
    const __half* k_base = k_cache + slot_off + kv_head * 128u + lane * 4u;
    const __half* v_base = v_cache + slot_off + kv_head * 128u + lane * 4u;

    for (uint32_t t = sg_id; t <= tok_pos; t += n_sg) {
        size_t off = size_t(t) * kv_dim;
        float4 k4 = load_half4_as_f4(k_base + off);
        float score = warp_sum(dot4(q4, k4)) * scale_log2e;

        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
        float beta  = fast_exp2f(score - m_new);
        float4 v4 = load_half4_as_f4(v_base + off);
        o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
        o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
        o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
        o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }

    float4 v;
    if (n_sg > 1u) {
        __shared__ float  s_m[16];
        __shared__ float  s_l[16];
        __shared__ float4 s_o[16][32];
        if (lane == 0u) {
            s_m[sg_id] = m_run;
            s_l[sg_id] = l_run;
        }
        s_o[sg_id][lane] = o_run;
        __syncthreads();

        if (sg_id != 0u) return;

        float m_all = -1e38f;
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) {
                float c = fast_exp2f(s_m[s] - m_all);
                float4 os = s_o[s][lane];
                o_all.x = fmaf(os.x, c, o_all.x);
                o_all.y = fmaf(os.y, c, o_all.y);
                o_all.z = fmaf(os.z, c, o_all.z);
                o_all.w = fmaf(os.w, c, o_all.w);
                l_all = fmaf(s_l[s], c, l_all);
            }
        }
        float inv_l = 1.0f / l_all;
        v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    } else {
        float inv_l = 1.0f / l_run;
        v = make_float4(o_run.x * inv_l, o_run.y * inv_l, o_run.z * inv_l, o_run.w * inv_l);
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
        v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        float4 p4 = warp_shfl_xor_f4(v, 1);
        v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
        float4 p8 = warp_shfl_xor_f4(v, 2);
        v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
        float4 p16 = warp_shfl_xor_f4(v, 4);
        v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
        float4 p32 = warp_shfl_xor_f4(v, 8);
        v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
        v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

__global__ void twindragon_gqa_attention_f16_slots(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaAttnParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t tok_pos = d_pos[tok];
    const uint32_t slot    = d_slots[tok];
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim = p.n_q_heads * hd;
    const uint32_t kv_dim = p.n_kv_heads * hd;

    const float* q_head = q + size_t(tok) * q_dim + head * hd;
    float* out_head = attn_out + size_t(tok) * q_dim + head * hd;
    const size_t slot_off = size_t(slot) * size_t(slot_stride) * kv_dim;

    float m_run = -1e38f;
    float l_run = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t n_iters = (hd + 31u) / 32u;

    for (uint32_t t = 0u; t <= tok_pos; ++t) {
        size_t off = slot_off + size_t(t) * kv_dim + kv_head * hd;
        float partial = 0.0f;
        for (uint32_t k = 0u; k < n_iters; ++k) {
            uint32_t idx = k * 32u + lane;
            if (idx < hd) partial = fmaf(q_head[idx], __half2float(k_cache[off + idx]), partial);
        }
        float score = warp_sum(partial) * p.inv_sqrt_hd;
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        float beta  = expf(score - m_new);
        for (uint32_t k = 0u; k < n_iters; ++k) {
            uint32_t idx = k * 32u + lane;
            if (idx < hd) o_reg[k] = fmaf(o_reg[k], alpha, __half2float(v_cache[off + idx]) * beta);
        }
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
    }
    float inv_l = 1.0f / l_run;
    for (uint32_t k = 0u; k < n_iters; ++k) {
        uint32_t idx = k * 32u + lane;
        if (idx < hd) out_head[idx] = o_reg[k] * inv_l;
    }
}

// =============================================================================
// 5C. Opt-in RHT-64 Rotated Quantized KV Cache Kernels (hd == 128)
//     kv_mode == 1: RHT-I8 (2.0x smaller KV, cosine > 0.9999)
//     kv_mode == 2: RHT-Q4 (3.76x smaller KV, packed 4-bit K & V + 2 half scales)
//     Default remains strictly lossless FP16 (kv_mode == 0).
// =============================================================================

__global__ void twindragon_qk_norm_rope_kv_write_quant_hd128(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    QkRopeKvQuantParams p
) {
    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = p.n_q_heads + p.n_kv_heads;
    if (head_global >= total_heads) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t tok_pos = d_slots ? d_pos[tok] : ((d_pos ? d_pos[0] : p.pos) + tok);
    const uint32_t kv_pos  = d_slots ? (d_slots[tok] * slot_stride + tok_pos) : tok_pos;
    const bool is_q = (head_global < p.n_q_heads);
    const uint32_t h = is_q ? head_global : (head_global - p.n_q_heads);

    float* q_tok = q + size_t(tok) * (p.n_q_heads * 128u);
    float* k_tok = k + size_t(tok) * (p.n_kv_heads * 128u);
    const float* v_tok = v + size_t(tok) * (p.n_kv_heads * 128u);

    float* vec = is_q ? (q_tok + h * 128u) : (k_tok + h * 128u);
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const float* nw = is_q ? q_norm : k_norm;

    float inv_rms = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (uint32_t i = lane; i < 128u; i += 32u) {
            float x = vec[i];
            ss = fmaf(x, x, ss);
        }
        inv_rms = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + p.eps);
    }

    const float* cos_row = rope_cos + size_t(tok_pos) * 64u;
    const float* sin_row = rope_sin + size_t(tok_pos) * 64u;

    __shared__ float s_buf[128];
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t j = pass * 32u + lane;
        float x0 = vec[j];
        float x1 = vec[j + 64u];
        if (do_norm) {
            x0 = x0 * inv_rms * nw[j];
            x1 = x1 * inv_rms * nw[j + 64u];
        }
        float c = cos_row[j];
        float s = sin_row[j];
        s_buf[j]       = x0 * c - x1 * s;
        s_buf[j + 64u] = x1 * c + x0 * s;
    }
    __syncthreads();

    float4 x = *reinterpret_cast<const float4*>(&s_buf[lane * 4u]);
    const float4 rht_s = kv_rht_signs(lane);
    x = fwht64_in_warp(make_float4(x.x * rht_s.x, x.y * rht_s.y, x.z * rht_s.z, x.w * rht_s.w), lane);

    if (is_q) {
        *reinterpret_cast<float4*>(q_tok + h * 128u + lane * 4u) = x;
        return;
    }

    const float qmax = (p.kv_mode == 2u) ? 7.0f : 127.0f;
    const uint32_t half_idx = lane >> 4; // 0 or 1
    const size_t sc_base = size_t(kv_pos) * (p.n_kv_heads * 2u) + h * 2u;

    // Quantize rotated K
    float mk = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, 1));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, 2));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, 4));
    mk = fmaxf(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, 8));
    float k_sc = mk / qmax;
    if ((lane & 15u) == 0u) {
        k_scales[sc_base + half_idx] = __float2half(k_sc);
    }
    int kq0 = 0, kq1 = 0, kq2 = 0, kq3 = 0;
    if (k_sc > 1e-15f) {
        float inv_k = 1.0f / k_sc;
        kq0 = __float2int_rn(clampf(x.x * inv_k, -qmax, qmax));
        kq1 = __float2int_rn(clampf(x.y * inv_k, -qmax, qmax));
        kq2 = __float2int_rn(clampf(x.z * inv_k, -qmax, qmax));
        kq3 = __float2int_rn(clampf(x.w * inv_k, -qmax, qmax));
    }
    if (p.kv_mode == 2u) {
        uint16_t kp = static_cast<uint16_t>(
            uint32_t(kq0 + 8) | (uint32_t(kq1 + 8) << 4) | (uint32_t(kq2 + 8) << 8) | (uint32_t(kq3 + 8) << 12)
        );
        reinterpret_cast<uint16_t*>(k_cache)[size_t(kv_pos) * (p.n_kv_heads * 32u) + h * 32u + lane] = kp;
    } else {
        char4 kout = make_char4(
            static_cast<signed char>(kq0), static_cast<signed char>(kq1),
            static_cast<signed char>(kq2), static_cast<signed char>(kq3)
        );
        *reinterpret_cast<char4*>(k_cache + size_t(kv_pos) * (p.n_kv_heads * 128u) + h * 128u + lane * 4u) = kout;
    }

    // Rotate & quantize V
    float4 vx = *reinterpret_cast<const float4*>(v_tok + h * 128u + lane * 4u);
    vx = fwht64_in_warp(make_float4(vx.x * rht_s.x, vx.y * rht_s.y, vx.z * rht_s.z, vx.w * rht_s.w), lane);
    float mv = fmaxf(fmaxf(fabsf(vx.x), fabsf(vx.y)), fmaxf(fabsf(vx.z), fabsf(vx.w)));
    mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 1));
    mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 2));
    mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 4));
    mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 8));
    float v_sc = mv / qmax;
    if ((lane & 15u) == 0u) {
        v_scales[sc_base + half_idx] = __float2half(v_sc);
    }
    int vq0 = 0, vq1 = 0, vq2 = 0, vq3 = 0;
    if (v_sc > 1e-15f) {
        float inv_v = 1.0f / v_sc;
        vq0 = __float2int_rn(clampf(vx.x * inv_v, -qmax, qmax));
        vq1 = __float2int_rn(clampf(vx.y * inv_v, -qmax, qmax));
        vq2 = __float2int_rn(clampf(vx.z * inv_v, -qmax, qmax));
        vq3 = __float2int_rn(clampf(vx.w * inv_v, -qmax, qmax));
    }
    if (p.kv_mode == 2u) {
        uint16_t vp = static_cast<uint16_t>(
            uint32_t(vq0 + 8) | (uint32_t(vq1 + 8) << 4) | (uint32_t(vq2 + 8) << 8) | (uint32_t(vq3 + 8) << 12)
        );
        reinterpret_cast<uint16_t*>(v_cache)[size_t(kv_pos) * (p.n_kv_heads * 32u) + h * 32u + lane] = vp;
    } else {
        char4 vout = make_char4(
            static_cast<signed char>(vq0), static_cast<signed char>(vq1),
            static_cast<signed char>(vq2), static_cast<signed char>(vq3)
        );
        *reinterpret_cast<char4*>(v_cache + size_t(kv_pos) * (p.n_kv_heads * 128u) + h * 128u + lane * 4u) = vout;
    }
}

__global__ void twindragon_gqa_quant_rht64_quant_x_hd128(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slots,
    uint32_t slot_stride,
    GqaQuantParams p
) {
    const uint32_t head = blockIdx.x;
    const uint32_t tok  = blockIdx.y;
    const uint32_t n_sg = blockDim.x >> 5;
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t tok_pos = d_slots ? d_pos[tok] : ((d_pos ? d_pos[0] : p.pos) + tok);
    const size_t slot_tok_off = d_slots ? (size_t(d_slots[tok]) * size_t(slot_stride)) : 0u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t kv_head = head / gqa_group;
    const uint32_t q_dim = p.n_q_heads * 128u;
    const uint32_t half_idx = lane >> 4;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(tok) * q_dim + head * 128u + lane * 4u);
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t sc_stride = p.n_kv_heads * 2u;
    const uint32_t sc_head_off = kv_head * 2u + half_idx;

    if (p.kv_mode == 2u) {
        const uint16_t* k_base = reinterpret_cast<const uint16_t*>(k_cache) + kv_head * 32u + lane;
        const uint16_t* v_base = reinterpret_cast<const uint16_t*>(v_cache) + kv_head * 32u + lane;
        const uint32_t q4_stride = p.n_kv_heads * 32u;
        for (uint32_t t = sg_id; t <= tok_pos; t += n_sg) {
            size_t t_abs = slot_tok_off + size_t(t);
            size_t sc_off = t_abs * sc_stride + sc_head_off;
            float k_sc = __half2float(k_scales[sc_off]);
            uint16_t kp = k_base[t_abs * q4_stride];
            float4 k4 = make_float4(
                (float(kp & 15u) - 8.0f) * k_sc,
                (float((kp >> 4) & 15u) - 8.0f) * k_sc,
                (float((kp >> 8) & 15u) - 8.0f) * k_sc,
                (float((kp >> 12) & 15u) - 8.0f) * k_sc
            );
            float score = warp_sum(dot4(q4, k4)) * p.inv_sqrt_hd;

            float m_new = fmaxf(m_run, score);
            float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            float beta  = expf(score - m_new);
            float v_sc = __half2float(v_scales[sc_off]);
            uint16_t vp = v_base[t_abs * q4_stride];
            float4 v4 = make_float4(
                (float(vp & 15u) - 8.0f) * v_sc,
                (float((vp >> 4) & 15u) - 8.0f) * v_sc,
                (float((vp >> 8) & 15u) - 8.0f) * v_sc,
                (float((vp >> 12) & 15u) - 8.0f) * v_sc
            );
            o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
            o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
            o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
            o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
            l_run = fmaf(l_run, alpha, beta);
            m_run = m_new;
        }
    } else {
        const uint8_t* k_base = k_cache + kv_head * 128u + lane * 4u;
        const uint8_t* v_base = v_cache + kv_head * 128u + lane * 4u;
        const uint32_t i8_stride = p.n_kv_heads * 128u;
        for (uint32_t t = sg_id; t <= tok_pos; t += n_sg) {
            size_t t_abs = slot_tok_off + size_t(t);
            size_t sc_off = t_abs * sc_stride + sc_head_off;
            float k_sc = __half2float(k_scales[sc_off]);
            char4 kc = *reinterpret_cast<const char4*>(k_base + t_abs * i8_stride);
            float4 k4 = make_float4(float(kc.x) * k_sc, float(kc.y) * k_sc, float(kc.z) * k_sc, float(kc.w) * k_sc);
            float score = warp_sum(dot4(q4, k4)) * p.inv_sqrt_hd;

            float m_new = fmaxf(m_run, score);
            float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            float beta  = expf(score - m_new);
            float v_sc = __half2float(v_scales[sc_off]);
            char4 vc = *reinterpret_cast<const char4*>(v_base + t_abs * i8_stride);
            float4 v4 = make_float4(float(vc.x) * v_sc, float(vc.y) * v_sc, float(vc.z) * v_sc, float(vc.w) * v_sc);
            o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
            o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
            o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
            o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
            l_run = fmaf(l_run, alpha, beta);
            m_run = m_new;
        }
    }

    float4 v;
    if (n_sg > 1u) {
        __shared__ float  s_m[16];
        __shared__ float  s_l[16];
        __shared__ float4 s_o[16][32];
        if (lane == 0u) {
            s_m[sg_id] = m_run;
            s_l[sg_id] = l_run;
        }
        s_o[sg_id][lane] = o_run;
        __syncthreads();

        if (sg_id != 0u) return;

        float m_all = -1e38f;
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        float4 o_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_sg; ++s) {
            if (s_l[s] > 0.0f) {
                float c = expf(s_m[s] - m_all);
                float4 os = s_o[s][lane];
                o_all.x = fmaf(os.x, c, o_all.x);
                o_all.y = fmaf(os.y, c, o_all.y);
                o_all.z = fmaf(os.z, c, o_all.z);
                o_all.w = fmaf(os.w, c, o_all.w);
                l_all = fmaf(s_l[s], c, l_all);
            }
        }
        float inv_l = 1.0f / l_all;
        v = make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l);
    } else {
        float inv_l = 1.0f / l_run;
        v = make_float4(o_run.x * inv_l, o_run.y * inv_l, o_run.z * inv_l, o_run.w * inv_l);
    }

    // Undo KV RHT-64 rotation in registers before o_proj's RHT-64 + A8 quant!
    v = fwht64_in_warp(v, lane);
    {
        float4 ks = kv_rht_signs(lane);
        v.x *= ks.x; v.y *= ks.y; v.z *= ks.z; v.w *= ks.w;
    }

    if (p.has_rht != 0u) {
        char4 sg = *reinterpret_cast<const char4*>(signs + head * 128u + lane * 4u);
        v = fwht64_in_warp(make_float4(v.x * float(sg.x), v.y * float(sg.y), v.z * float(sg.z), v.w * float(sg.w)), lane);
    }

    float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sc = td_warp128_group_scale(
        local_max, lane, head, p.group_elems, p.qmax,
        x_scales + size_t(tok) * p.num_groups, p.num_groups
    );

    char4 q4_out;
    if (sc > 1e-15f) {
        float inv_sc = 1.0f / sc;
        q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
        q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
        q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
        q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
    } else {
        q4_out = make_char4(0, 0, 0, 0);
    }
    *reinterpret_cast<char4*>(x_q8 + size_t(tok) * q_dim + head * 128u + lane * 4u) = q4_out;
}

// 8:1 / 4:1 / 1:1 GQA Head-Grouped Split-K Stage 1 for RHT-I8 / RHT-Q4 KV Cache!
// Shares Stage 2 (`twindragon_gqa_grouped_splitk_s2`) via `p.kv_mode != 0` and base-2 exp (`fast_exp2f`).
__global__ void twindragon_gqa_quant_grouped_splitk_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float4* __restrict__ part_o,
    const uint32_t* __restrict__ d_pos,
    GqaSplitKParams p
) {
    const uint32_t kv_head = blockIdx.x;
    const uint32_t split   = blockIdx.y;
    const uint32_t sg_id   = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t gqa_group = p.n_q_heads / p.n_kv_heads;
    const uint32_t head = kv_head * gqa_group + sg_id;

    const uint32_t total_t = (d_pos ? d_pos[0] : p.pos) + 1u;
    const uint32_t chunk = (total_t + p.n_splits - 1u) / p.n_splits;
    const uint32_t t_start = split * chunk;
    const uint32_t t_end   = (t_start + chunk < total_t) ? (t_start + chunk) : total_t;

    const float4 q4 = *reinterpret_cast<const float4*>(q + size_t(head) * 128u + lane * 4u);
    const float scale_log2e = p.inv_sqrt_hd * 1.4426950408889634f;
    float m_run = -1e38f;
    float l_run = 0.0f;
    float4 o_run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t half_idx = lane >> 4;
    const uint32_t sc_stride = p.n_kv_heads * 2u;
    const uint32_t sc_head_off = kv_head * 2u + half_idx;

    if (gqa_group == 1u) {
        if (p.kv_mode == 2u) {
            const uint16_t* k_base = reinterpret_cast<const uint16_t*>(k_cache) + kv_head * 32u + lane;
            const uint16_t* v_base = reinterpret_cast<const uint16_t*>(v_cache) + kv_head * 32u + lane;
            const uint32_t q4_stride = p.n_kv_heads * 32u;
            for (uint32_t t = t_start; t < t_end; ++t) {
                size_t sc_off = size_t(t) * sc_stride + sc_head_off;
                float k_sc = __half2float(k_scales[sc_off]);
                uint16_t kp = k_base[size_t(t) * q4_stride];
                float4 k4 = make_float4(
                    (float(kp & 15u) - 8.0f) * k_sc,
                    (float((kp >> 4) & 15u) - 8.0f) * k_sc,
                    (float((kp >> 8) & 15u) - 8.0f) * k_sc,
                    (float((kp >> 12) & 15u) - 8.0f) * k_sc
                );
                float score = warp_sum(dot4(q4, k4)) * scale_log2e;
                float m_new = fmaxf(m_run, score);
                float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
                float beta  = fast_exp2f(score - m_new);
                float v_sc = __half2float(v_scales[sc_off]);
                uint16_t vp = v_base[size_t(t) * q4_stride];
                float4 v4 = make_float4(
                    (float(vp & 15u) - 8.0f) * v_sc,
                    (float((vp >> 4) & 15u) - 8.0f) * v_sc,
                    (float((vp >> 8) & 15u) - 8.0f) * v_sc,
                    (float((vp >> 12) & 15u) - 8.0f) * v_sc
                );
                o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
                o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
                o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
                o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
                l_run = fmaf(l_run, alpha, beta);
                m_run = m_new;
            }
        } else {
            const uint8_t* k_base = k_cache + kv_head * 128u + lane * 4u;
            const uint8_t* v_base = v_cache + kv_head * 128u + lane * 4u;
            const uint32_t i8_stride = p.n_kv_heads * 128u;
            for (uint32_t t = t_start; t < t_end; ++t) {
                size_t sc_off = size_t(t) * sc_stride + sc_head_off;
                float k_sc = __half2float(k_scales[sc_off]);
                char4 kc = *reinterpret_cast<const char4*>(k_base + size_t(t) * i8_stride);
                float4 k4 = make_float4(float(kc.x) * k_sc, float(kc.y) * k_sc, float(kc.z) * k_sc, float(kc.w) * k_sc);
                float score = warp_sum(dot4(q4, k4)) * scale_log2e;
                float m_new = fmaxf(m_run, score);
                float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
                float beta  = fast_exp2f(score - m_new);
                float v_sc = __half2float(v_scales[sc_off]);
                char4 vc = *reinterpret_cast<const char4*>(v_base + size_t(t) * i8_stride);
                float4 v4 = make_float4(float(vc.x) * v_sc, float(vc.y) * v_sc, float(vc.z) * v_sc, float(vc.w) * v_sc);
                o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
                o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
                o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
                o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
                l_run = fmaf(l_run, alpha, beta);
                m_run = m_new;
            }
        }
    } else {
        // Dequantize ONCE on cooperative DRAM load into __shared__ __half (amortized across GQA group!)
        // +4 half pad per row (264 bytes/row) eliminates shared-memory bank conflicts with 64-bit LDS/STS.
        __shared__ __align__(8) __half s_k[16][132];
        __shared__ __align__(8) __half s_v[16][132];

        if (p.kv_mode == 2u) {
            const uint16_t* k_base = reinterpret_cast<const uint16_t*>(k_cache) + kv_head * 32u + lane;
            const uint16_t* v_base = reinterpret_cast<const uint16_t*>(v_cache) + kv_head * 32u + lane;
            const uint32_t q4_stride = p.n_kv_heads * 32u;
            for (uint32_t tb = t_start; tb < t_end; tb += gqa_group) {
                uint32_t t_load = tb + sg_id;
                if (t_load < t_end) {
                    size_t sc_off = size_t(t_load) * sc_stride + sc_head_off;
                    float k_sc = __half2float(k_scales[sc_off]);
                    float v_sc = __half2float(v_scales[sc_off]);
                    uint16_t kp = k_base[size_t(t_load) * q4_stride];
                    uint16_t vp = v_base[size_t(t_load) * q4_stride];
                    __half2 kh0 = __floats2half2_rn((float(kp & 15u) - 8.0f) * k_sc, (float((kp >> 4) & 15u) - 8.0f) * k_sc);
                    __half2 kh1 = __floats2half2_rn((float((kp >> 8) & 15u) - 8.0f) * k_sc, (float((kp >> 12) & 15u) - 8.0f) * k_sc);
                    __half2 vh0 = __floats2half2_rn((float(vp & 15u) - 8.0f) * v_sc, (float((vp >> 4) & 15u) - 8.0f) * v_sc);
                    __half2 vh1 = __floats2half2_rn((float((vp >> 8) & 15u) - 8.0f) * v_sc, (float((vp >> 12) & 15u) - 8.0f) * v_sc);
                    *reinterpret_cast<uint2*>(&s_k[sg_id][lane * 4u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&kh0), *reinterpret_cast<const uint32_t*>(&kh1)
                    );
                    *reinterpret_cast<uint2*>(&s_v[sg_id][lane * 4u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&vh0), *reinterpret_cast<const uint32_t*>(&vh1)
                    );
                }
                __syncthreads();

                uint32_t cnt = (gqa_group < t_end - tb) ? gqa_group : (t_end - tb);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    float4 k4 = load_half4_from_u2(*reinterpret_cast<const uint2*>(&s_k[j][lane * 4u]));
                    float score = warp_sum(dot4(q4, k4)) * scale_log2e;
                    float m_new = fmaxf(m_run, score);
                    float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
                    float beta  = fast_exp2f(score - m_new);
                    float4 v4 = load_half4_from_u2(*reinterpret_cast<const uint2*>(&s_v[j][lane * 4u]));
                    o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
                    o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
                    o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
                    o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
                    l_run = fmaf(l_run, alpha, beta);
                    m_run = m_new;
                }
                __syncthreads();
            }
        } else {
            const uint8_t* k_base = k_cache + kv_head * 128u + lane * 4u;
            const uint8_t* v_base = v_cache + kv_head * 128u + lane * 4u;
            const uint32_t i8_stride = p.n_kv_heads * 128u;
            for (uint32_t tb = t_start; tb < t_end; tb += gqa_group) {
                uint32_t t_load = tb + sg_id;
                if (t_load < t_end) {
                    size_t sc_off = size_t(t_load) * sc_stride + sc_head_off;
                    float k_sc = __half2float(k_scales[sc_off]);
                    float v_sc = __half2float(v_scales[sc_off]);
                    char4 kc = *reinterpret_cast<const char4*>(k_base + size_t(t_load) * i8_stride);
                    char4 vc = *reinterpret_cast<const char4*>(v_base + size_t(t_load) * i8_stride);
                    __half2 kh0 = __floats2half2_rn(float(kc.x) * k_sc, float(kc.y) * k_sc);
                    __half2 kh1 = __floats2half2_rn(float(kc.z) * k_sc, float(kc.w) * k_sc);
                    __half2 vh0 = __floats2half2_rn(float(vc.x) * v_sc, float(vc.y) * v_sc);
                    __half2 vh1 = __floats2half2_rn(float(vc.z) * v_sc, float(vc.w) * v_sc);
                    *reinterpret_cast<uint2*>(&s_k[sg_id][lane * 4u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&kh0), *reinterpret_cast<const uint32_t*>(&kh1)
                    );
                    *reinterpret_cast<uint2*>(&s_v[sg_id][lane * 4u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&vh0), *reinterpret_cast<const uint32_t*>(&vh1)
                    );
                }
                __syncthreads();

                uint32_t cnt = (gqa_group < t_end - tb) ? gqa_group : (t_end - tb);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    float4 k4 = load_half4_from_u2(*reinterpret_cast<const uint2*>(&s_k[j][lane * 4u]));
                    float score = warp_sum(dot4(q4, k4)) * scale_log2e;
                    float m_new = fmaxf(m_run, score);
                    float alpha = (l_run > 0.0f) ? fast_exp2f(m_run - m_new) : 0.0f;
                    float beta  = fast_exp2f(score - m_new);
                    float4 v4 = load_half4_from_u2(*reinterpret_cast<const uint2*>(&s_v[j][lane * 4u]));
                    o_run.x = fmaf(o_run.x, alpha, v4.x * beta);
                    o_run.y = fmaf(o_run.y, alpha, v4.y * beta);
                    o_run.z = fmaf(o_run.z, alpha, v4.z * beta);
                    o_run.w = fmaf(o_run.w, alpha, v4.w * beta);
                    l_run = fmaf(l_run, alpha, beta);
                    m_run = m_new;
                }
                __syncthreads();
            }
        }
    }

    const uint32_t slot = head * p.n_splits + split;
    if (lane == 0u) {
        part_m[slot] = m_run;
        part_l[slot] = l_run;
    }
    part_o[size_t(slot) * 32u + lane] = o_run;
}

// =============================================================================
// 6. Embedding Decode & 2-Stage On-GPU Greedy Argmax
// =============================================================================

__global__ void twindragon_embed_htwist(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    float* __restrict__ h_out,
    EmbedHTwistParams p,
    const uint32_t* __restrict__ tok_ids
) {
    const uint32_t tid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t chunks = p.cols >> 2;
    if (tid >= chunks) return;

    const uint32_t tok_idx = blockIdx.y;
    const uint32_t token_id = tok_ids[tok_idx];

    const uint32_t b = tid >> 6;
    const uint32_t c_in_b = tid & 63u;
    const uint32_t g = c_in_b >> 3;
    const uint32_t sub = c_in_b & 7u;
    const uint32_t is_hi = sub >> 2;
    const uint32_t c4 = sub & 3u;

    const uint8_t* blk = data + (size_t(token_id) * p.num_blocks + b) * p.block_stride;
    int32_t u0, u1, u2, u3;
    uint32_t tw;
    int32_t max_odd;

    if (p.k_bits == 4u) {
        uchar4 raw = *reinterpret_cast<const uchar4*>(blk + g * 16u + c4 * 4u);
        u0 = is_hi ? (raw.x >> 4) : (raw.x & 15);
        u1 = is_hi ? (raw.y >> 4) : (raw.y & 15);
        u2 = is_hi ? (raw.z >> 4) : (raw.z & 15);
        u3 = is_hi ? (raw.w >> 4) : (raw.w & 15);
        tw = (uint32_t(blk[128u + g]) >> sub) & 1u;
        max_odd = 15;
    } else if (p.k_bits == 5u) {
        uchar4 raw = *reinterpret_cast<const uchar4*>(blk + g * 16u + c4 * 4u);
        uint32_t h_idx = g >> 2;
        uint32_t bit_pos = (g & 3u) * 2u + is_hi;
        uchar4 qh = *reinterpret_cast<const uchar4*>(blk + 128u + h_idx * 16u + c4 * 4u);
        u0 = (is_hi ? (raw.x >> 4) : (raw.x & 15)) | (((qh.x >> bit_pos) & 1) << 4);
        u1 = (is_hi ? (raw.y >> 4) : (raw.y & 15)) | (((qh.y >> bit_pos) & 1) << 4);
        u2 = (is_hi ? (raw.z >> 4) : (raw.z & 15)) | (((qh.z >> bit_pos) & 1) << 4);
        u3 = (is_hi ? (raw.w >> 4) : (raw.w & 15)) | (((qh.w >> bit_pos) & 1) << 4);
        tw = (uint32_t(blk[160u + g]) >> sub) & 1u;
        max_odd = 31;
    } else if (p.k_bits == 24u || p.k_bits == 60u || p.k_bits == 102u || p.k_bits == 103u) {
        uint32_t c_sb = g * 8u + sub;
        uint32_t w4;
        if (p.k_bits == 24u) {
            w4 = __ldg(&F24_LUT_I8X4[f24_idx_from_blk(blk, c_sb)]);
        } else if (p.k_bits == 60u) {
            w4 = __ldg(&F600_LUT_I8X4[blk[c_sb]]);
        } else if (p.k_bits == 102u) {
            uint32_t p0, p1, p2, p3;
            load_c2g_g8(blk, g, p0, p1, p2, p3);
            uint32_t pk = sub >> 1u;
            uint32_t pv = (pk == 0u) ? p0 : ((pk == 1u) ? p1 : ((pk == 2u) ? p2 : p3));
            w4 = decode_c2g_half_ldg(pv, sub & 1u);
        } else {
            uint32_t p0, p1, p2, p3;
            load_c3g_g8(blk, g, p0, p1, p2, p3);
            uint32_t pk = sub >> 1u;
            uint32_t pv = (pk == 0u) ? p0 : ((pk == 1u) ? p1 : ((pk == 2u) ? p2 : p3));
            w4 = decode_c3g_half_base_ldg(pv, sub & 1u);
        }
        uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        float sc = __half2float(w_scales[size_t(token_id) * p.num_groups + g_idx]);
        float* dst = h_out + size_t(tok_idx) * p.cols + tid * 4u;
        *reinterpret_cast<float4*>(dst) = make_float4(
            float(int8_t(w4 & 0xFFu)) * sc,
            float(int8_t((w4 >> 8u) & 0xFFu)) * sc,
            float(int8_t((w4 >> 16u) & 0xFFu)) * sc,
            float(int8_t((w4 >> 24u) & 0xFFu)) * sc
        );
        return;
    } else if (p.k_bits == 1u) {
        uint32_t h_idx = g >> 2;
        uint32_t bit_pos = (g & 3u) * 2u + is_hi;
        uchar4 qh = *reinterpret_cast<const uchar4*>(blk + h_idx * 16u + c4 * 4u);
        u0 = (qh.x >> bit_pos) & 1; u1 = (qh.y >> bit_pos) & 1;
        u2 = (qh.z >> bit_pos) & 1; u3 = (qh.w >> bit_pos) & 1;
        tw = (uint32_t(blk[32u + g]) >> sub) & 1u;
        max_odd = 1;
    } else if (p.k_bits == 2u) {
        uint32_t pair = g >> 1;
        uint32_t sh = (g & 1u) * 4u + is_hi * 2u;
        uchar4 raw = *reinterpret_cast<const uchar4*>(blk + pair * 16u + c4 * 4u);
        u0 = (raw.x >> sh) & 3; u1 = (raw.y >> sh) & 3;
        u2 = (raw.z >> sh) & 3; u3 = (raw.w >> sh) & 3;
        tw = (uint32_t(blk[64u + g]) >> sub) & 1u;
        max_odd = 3;
    } else {
        uint32_t pair = g >> 1;
        uint32_t sh = (g & 1u) * 4u + is_hi * 2u;
        uint32_t h_idx = g >> 2;
        uint32_t bit_pos = (g & 3u) * 2u + is_hi;
        uchar4 raw = *reinterpret_cast<const uchar4*>(blk + pair * 16u + c4 * 4u);
        uchar4 qh  = *reinterpret_cast<const uchar4*>(blk + 64u + h_idx * 16u + c4 * 4u);
        u0 = ((raw.x >> sh) & 3) | (((qh.x >> bit_pos) & 1) << 2);
        u1 = ((raw.y >> sh) & 3) | (((qh.y >> bit_pos) & 1) << 2);
        u2 = ((raw.z >> sh) & 3) | (((qh.z >> bit_pos) & 1) << 2);
        u3 = ((raw.w >> sh) & 3) | (((qh.w >> bit_pos) & 1) << 2);
        tw = (uint32_t(blk[96u + g]) >> sub) & 1u;
        max_odd = 7;
    }

    int32_t q0 = (u0 << 1) - max_odd;
    int32_t q1 = (u1 << 1) - max_odd;
    int32_t q2 = (u2 << 1) - max_odd;
    int32_t q3 = (u3 << 1) - max_odd;
    int32_t w0 = tw ? (-q0 + q1) : q0;
    int32_t w1 = tw ? (-q0 - q1) : q1;
    int32_t w2 = tw ? (-q2 + q3) : q2;
    int32_t w3 = tw ? (-q2 - q3) : q3;

    uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
    float sc = __half2float(w_scales[size_t(token_id) * p.num_groups + g_idx]);
    float* dst = h_out + size_t(tok_idx) * p.cols + tid * 4u;
    *reinterpret_cast<float4*>(dst) = make_float4(w0 * sc, w1 * sc, w2 * sc, w3 * sc);
}

__global__ void twindragon_embed_bf16(
    const uint16_t* __restrict__ embed_bf16,
    float* __restrict__ h_out,
    uint32_t dim,
    const uint32_t* __restrict__ tok_ids
) {
    const uint32_t tid = blockIdx.x * 128u + threadIdx.x;
    if (tid >= dim) return;
    const uint32_t tok_idx = blockIdx.y;
    const uint32_t token_id = tok_ids[tok_idx];
    uint32_t bits = uint32_t(embed_bf16[size_t(token_id) * dim + tid]) << 16;
    h_out[size_t(tok_idx) * dim + tid] = __uint_as_float(bits);
}

__global__ void twindragon_argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t n
) {
    const uint32_t tg_id = blockIdx.x;
    const uint32_t tok   = blockIdx.y;
    const uint32_t n_tgs = gridDim.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const float* logits_tok = logits + size_t(tok) * n;

    float best_v = -1e38f;
    uint32_t best_i = 0u;

    const uint32_t stride = n_tgs * 256u;
    if ((n & 3u) == 0u) {
        const uint32_t n4 = n >> 2;
        const float4* logits4 = reinterpret_cast<const float4*>(logits_tok);
        for (uint32_t i = tg_id * 256u + tid; i < n4; i += stride) {
            float4 v = logits4[i];
            uint32_t base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tg_id * 256u + tid; i < n; i += stride) {
            float v = logits_tok[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -1e38f;
        uint32_t i = (lane < 8u) ? sg_i[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            part_val[size_t(tok) * n_tgs + tg_id] = v;
            part_idx[size_t(tok) * n_tgs + tg_id] = i;
        }
    }
}

__global__ void twindragon_argmax_stage2_f32(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_tok,
    uint32_t n_parts
) {
    const uint32_t tok   = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const float* pv = part_val + size_t(tok) * n_parts;
    const uint32_t* pi = part_idx + size_t(tok) * n_parts;

    float v = (tid < n_parts) ? pv[tid] : -1e38f;
    uint32_t i = (tid < n_parts) ? pi[tid] : 0u;

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }

    __shared__ float sg_v[4];
    __shared__ uint32_t sg_i[4];
    if (lane == 0u) { sg_v[sg_id] = v; sg_i[sg_id] = i; }
    __syncthreads();

    if (sg_id == 0u) {
        float fv = (lane < 2u) ? sg_v[lane] : -1e38f;
        uint32_t fi = (lane < 2u) ? sg_i[lane] : 0u;
        float ov = __shfl_down_sync(0xFFFFFFFFu, fv, 1);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, fi, 1);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        if (lane == 0u) out_tok[tok] = fi;
    }
}

__global__ void twindragon_argmax_batched_f32(
    const float* __restrict__ logits_batch,
    uint32_t* __restrict__ out_toks,
    uint32_t n
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const float* logits = logits_batch + size_t(tok) * n;

    float best_v = -1e38f;
    uint32_t best_i = 0u;

    if ((n & 3u) == 0u) {
        const uint32_t n4 = n >> 2;
        const float4* logits4 = reinterpret_cast<const float4*>(logits);
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v = logits4[i];
            uint32_t base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < n; i += 256u) {
            float v = logits[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float sg_v[8];
    __shared__ uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -1e38f;
        uint32_t i = (lane < 8u) ? sg_i[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) out_toks[tok] = i;
    }
}

__global__ void twindragon_eval_probe_score_rows(
    const float* __restrict__ logits_batch,   // [rows, vocab]
    const uint32_t* __restrict__ targets,     // [rows]
    const uint32_t* __restrict__ topk_ids,    // [rows * topk]
    uint32_t* __restrict__ out_argmax,        // [rows]
    double* __restrict__ out_lse,             // [rows]
    float* __restrict__ out_target_logit,     // [rows]
    float* __restrict__ out_topk_logits,      // [rows * topk]
    uint32_t vocab,
    uint32_t topk
) {
    const uint32_t r     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const float* row     = logits_batch + size_t(r) * vocab;

    // Pass 1: exact max & lowest-index argmax (coalesced across 256 threads)
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float    sg_v[8];
    __shared__ uint32_t sg_i[8];
    __shared__ float    s_max;
    if (lane == 0u) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    __syncthreads();
    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint32_t i = (lane < 8u) ? sg_i[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            s_max = v;
            out_argmax[r] = i;
        }
    }
    __syncthreads();

    // Pass 2: exact FP64 sum_exp -> lse = max_l + log(sum_exp)
    const double max_d = double(s_max);
    double sum_exp = 0.0;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        sum_exp += exp(double(row[i]) - max_d);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_exp += __shfl_down_sync(0xFFFFFFFFu, sum_exp, off);
    }
    __shared__ double sg_s[8];
    if (lane == 0u) sg_s[sg_id] = sum_exp;
    __syncthreads();
    if (sg_id == 0u) {
        double s = (lane < 8u) ? sg_s[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        }
        if (lane == 0u) {
            out_lse[r] = max_d + log(s);
            uint32_t tgt = targets[r];
            out_target_logit[r] = (tgt < vocab) ? row[tgt] : 0.0f;
        }
    }

    // Gather reference top-K logits directly on GPU
    const uint32_t* r_ids = topk_ids + size_t(r) * topk;
    float* r_out = out_topk_logits + size_t(r) * topk;
    for (uint32_t j = tid; j < topk; j += 256u) {
        uint32_t id = r_ids[j];
        r_out[j] = (id < vocab) ? row[id] : 0.0f;
    }
}

// =============================================================================
// 7. Sparse Mixture-of-Experts (MoE) Kernels
// =============================================================================

__global__ void twindragon_moe_router_topk(
    const float* __restrict__ x_norm,
    const float* __restrict__ router_gate,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    MoeRouterParams p
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t d4  = dim >> 2;
    const uint32_t n_exp = p.num_experts;

    const float4* x4 = reinterpret_cast<const float4*>(x_norm + size_t(tok) * dim);

    __shared__ float s_logits[256];
    __shared__ float sg_val[8];
    __shared__ uint32_t sg_idx[8];
    __shared__ uint32_t s_top_ids[32];
    __shared__ float s_top_w[32];

    for (uint32_t e = sg_id; e < n_exp; e += 8u) {
        const float4* r4 = reinterpret_cast<const float4*>(router_gate + size_t(e) * dim);
        float acc = 0.0f;
        for (uint32_t i = lane; i < d4; i += 32u) acc += dot4(x4[i], r4[i]);
        float val = warp_sum(acc);
        if (lane == 0u) s_logits[e] = val;
    }
    __syncthreads();

    const float NEG_INF = -3.402823466e+38f;
    float v = (tid < n_exp) ? s_logits[tid] : NEG_INF;
    float sm = warp_max(v);
    if (lane == 0u) sg_val[sg_id] = sm;
    __syncthreads();

    if (sg_id == 0u) {
        float m = warp_max((lane < 8u) ? sg_val[lane] : NEG_INF);
        if (lane == 0u) sg_val[0] = m;
    }
    __syncthreads();
    const float max_l = sg_val[0];

    float p_val = (tid < n_exp) ? expf(v - max_l) : 0.0f;
    float ss = warp_sum(p_val);
    if (lane == 0u) sg_val[sg_id] = ss;
    __syncthreads();

    if (sg_id == 0u) {
        float s = warp_sum((lane < 8u) ? sg_val[lane] : 0.0f);
        if (lane == 0u) sg_val[0] = s;
    }
    __syncthreads();
    const float inv_sum = 1.0f / sg_val[0];
    float my_p = (tid < n_exp) ? (p_val * inv_sum) : NEG_INF;

    for (uint32_t slot = 0u; slot < p.top_k; ++slot) {
        float best_p = my_p;
        uint32_t best_e = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
            uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_p || (ov == best_p && oe < best_e)) { best_p = ov; best_e = oe; }
        }
        if (lane == 0u) { sg_val[sg_id] = best_p; sg_idx[sg_id] = best_e; }
        __syncthreads();

        if (sg_id == 0u) {
            float v2 = (lane < 8u) ? sg_val[lane] : NEG_INF;
            uint32_t i2 = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, v2, off);
                uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, i2, off);
                if (ov > v2 || (ov == v2 && oe < i2)) { v2 = ov; i2 = oe; }
            }
            if (lane == 0u) { s_top_w[slot] = v2; s_top_ids[slot] = i2; }
        }
        __syncthreads();
        if (tid == s_top_ids[slot]) my_p = NEG_INF;
    }

    if (sg_id == 0u) {
        size_t out_base = size_t(tok) * p.top_k;
        finalize_moe_topk_warp(
            lane, p.top_k, p.norm_topk_prob, p.top_p, p.min_k,
            (lane < p.top_k) ? s_top_ids[lane] : 0xFFFFFFFFu,
            (lane < p.top_k) ? s_top_w[lane] : 0.0f,
            topk_ids + out_base, topk_weights + out_base
        );
    }
}

__global__ void twindragon_moe_router_matvec_from_h(
    const float* __restrict__ h,
    const float* __restrict__ norm_w,
    const float* __restrict__ router_gate,
    float* __restrict__ logits_out,
    MoeRouterParams p,
    float eps
) {
    const uint32_t e   = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (e >= p.num_experts) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t d4  = dim >> 2;
    const float4* h4 = reinterpret_cast<const float4*>(h + size_t(tok) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    const float4* r4 = reinterpret_cast<const float4*>(router_gate + size_t(e) * dim);

    float ss = 0.0f, acc = 0.0f;
    for (uint32_t i = tid; i < d4; i += 64u) {
        float4 hv = h4[i];
        float4 wv = w4[i];
        float4 rv = r4[i];
        ss  += dot4(hv, hv);
        acc += dot4(make_float4(hv.x * wv.x, hv.y * wv.y, hv.z * wv.z, hv.w * wv.w), rv);
    }
    ss  = warp_sum(ss);
    acc = warp_sum(acc);

    __shared__ float sg_ss[2], sg_acc[2];
    if (lane == 0u) { sg_ss[sg_id] = ss; sg_acc[sg_id] = acc; }
    __syncthreads();

    if (tid == 0u) {
        float inv_rms = rsqrtf((sg_ss[0] + sg_ss[1]) / float(dim) + eps);
        logits_out[size_t(tok) * p.num_experts + e] = (sg_acc[0] + sg_acc[1]) * inv_rms;
    }
}

__global__ void twindragon_moe_router_matvec_4tok(
    const float* __restrict__ x_norm,
    const __half* __restrict__ router_gate_f16,
    float* __restrict__ logits_out,
    uint32_t dim,
    uint32_t num_experts,
    uint32_t batch
) {
    // High-occupancy 4-token-per-block FP16 Router for b=2..63 (halves router HBM bandwidth!):
    // Loads router_gate_f16[e] ONCE in half4->float4 registers and dots against 4 tokens simultaneously!
    // Grid: dim3(num_experts, ceil(batch / 4), 1), 128 threads -> 100% SM saturation!
    const uint32_t e      = blockIdx.x;
    const uint32_t t_base = blockIdx.y * 4u;
    if (e >= num_experts || t_base >= batch) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t d4    = dim >> 2;
    const uint32_t n_tok = (4u < batch - t_base) ? 4u : (batch - t_base);

    const __half* r_base = router_gate_f16 + size_t(e) * dim;
    const float4* x0 = reinterpret_cast<const float4*>(x_norm + size_t(t_base + 0u) * dim);
    const float4* x1 = (n_tok > 1u) ? reinterpret_cast<const float4*>(x_norm + size_t(t_base + 1u) * dim) : x0;
    const float4* x2 = (n_tok > 2u) ? reinterpret_cast<const float4*>(x_norm + size_t(t_base + 2u) * dim) : x0;
    const float4* x3 = (n_tok > 3u) ? reinterpret_cast<const float4*>(x_norm + size_t(t_base + 3u) * dim) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t i = tid; i < d4; i += 128u) {
        float4 rv = load_half4_as_f4(r_base + size_t(i) * 4u);
        a0 += dot4(x0[i], rv);
        if (n_tok > 1u) a1 += dot4(x1[i], rv);
        if (n_tok > 2u) a2 += dot4(x2[i], rv);
        if (n_tok > 3u) a3 += dot4(x3[i], rv);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);

    __shared__ float sg_a[4][4];
    if (lane == 0u) {
        sg_a[0][sg_id] = a0;
        sg_a[1][sg_id] = a1;
        sg_a[2][sg_id] = a2;
        sg_a[3][sg_id] = a3;
    }
    __syncthreads();

    if (tid < n_tok) {
        logits_out[size_t(t_base + tid) * num_experts + e] =
            (sg_a[tid][0] + sg_a[tid][1]) + (sg_a[tid][2] + sg_a[tid][3]);
    }
}

__global__ void twindragon_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void twindragon_moe_router_gemm_f16(
    const float* __restrict__ x_norm,
    const __half* __restrict__ router_gate_f16,
    float* __restrict__ logits_out,
    uint32_t dim,
    uint32_t num_experts,
    uint32_t batch
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // FP16 Tensor Core 64x64 Router GEMM: logits[tok, e] = dot(x_norm[tok], router_gate[e])
    // 64x less router_gate traffic vs 1-block/token scalar matvec!
    const uint32_t e_base = blockIdx.x * 64u;
    const uint32_t t_base = blockIdx.y * 64u;
    if (e_base >= num_experts || t_base >= batch) return;

    const uint32_t tid   = threadIdx.x; // 256 threads = 8 warps (4x2)
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg_m  = sg_id >> 1;  // 0..3 -> 16 experts
    const uint32_t sg_n  = sg_id & 1u;  // 0..1 -> 32 tokens
    const uint32_t grp   = lane >> 2;
    const uint32_t c4    = lane & 3u;

    const uint32_t r0 = sg_m * 16u + grp;
    const uint32_t r8 = r0 + 8u;
    const uint32_t e0 = e_base + r0;
    const uint32_t e8 = e_base + r8;
    const uint32_t n_off = sg_n * 32u;
    const uint32_t tile_n = (64u < batch - t_base) ? 64u : (batch - t_base);

    __shared__ __half s_R[64][36];
    __shared__ __half s_X[64][36];

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    const uint32_t lr = tid >> 2;         // 0..63
    const uint32_t lk = (tid & 3u) * 8u;  // 0, 8, 16, 24 (8 floats -> 4 half2s)

    const uint32_t n_splits = gridDim.z;
    const uint32_t split_id = blockIdx.z;
    const uint32_t k_tiles  = dim / 32u;
    const uint32_t t_per    = (k_tiles + n_splits - 1u) / n_splits;
    const uint32_t k_start  = split_id * t_per * 32u;
    const uint32_t k_end    = (k_start + t_per * 32u < dim) ? (k_start + t_per * 32u) : dim;
    if (k_start >= k_end) return;

    for (uint32_t k_base = k_start; k_base < k_end; k_base += 32u) {
        if (e_base + lr < num_experts) {
            uint4 rv = *reinterpret_cast<const uint4*>(
                router_gate_f16 + size_t(e_base + lr) * dim + k_base + lk
            );
            uint2* dst = reinterpret_cast<uint2*>(&s_R[lr][lk]);
            dst[0] = make_uint2(rv.x, rv.y);
            dst[1] = make_uint2(rv.z, rv.w);
        } else {
            uint2* dst = reinterpret_cast<uint2*>(&s_R[lr][lk]);
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
        }
        if (lr < tile_n) {
            const float4* src = reinterpret_cast<const float4*>(x_norm + size_t(t_base + lr) * dim + k_base + lk);
            __half2* dst = reinterpret_cast<__half2*>(&s_X[lr][lk]);
            float4 v0 = src[0], v1 = src[1];
            dst[0] = __floats2half2_rn(v0.x, v0.y); dst[1] = __floats2half2_rn(v0.z, v0.w);
            dst[2] = __floats2half2_rn(v1.x, v1.y); dst[3] = __floats2half2_rn(v1.z, v1.w);
        } else {
            __half2* dst = reinterpret_cast<__half2*>(&s_X[lr][lk]);
            __half2 z = __floats2half2_rn(0.0f, 0.0f);
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_R[r0][ks + c4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_R[r8][ks + c4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_R[r0][ks + c4 * 2u + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_R[r8][ks + c4 * 2u + 8u]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[n_off + nt * 8u + grp][ks + c4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[n_off + nt * 8u + grp][ks + c4 * 2u + 8u]);
                mma_f16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (n_splits > 1u) {
        if (e0 < num_experts) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      atomicAdd(&logits_out[size_t(t_base + col) * num_experts + e0],      acc[nt][0]);
                if (col + 1u < tile_n) atomicAdd(&logits_out[size_t(t_base + col + 1u) * num_experts + e0], acc[nt][1]);
            }
        }
        if (e8 < num_experts) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      atomicAdd(&logits_out[size_t(t_base + col) * num_experts + e8],      acc[nt][2]);
                if (col + 1u < tile_n) atomicAdd(&logits_out[size_t(t_base + col + 1u) * num_experts + e8], acc[nt][3]);
            }
        }
    } else {
        if (e0 < num_experts) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      logits_out[size_t(t_base + col) * num_experts + e0]      = acc[nt][0];
                if (col + 1u < tile_n) logits_out[size_t(t_base + col + 1u) * num_experts + e0] = acc[nt][1];
            }
        }
        if (e8 < num_experts) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      logits_out[size_t(t_base + col) * num_experts + e8]      = acc[nt][2];
                if (col + 1u < tile_n) logits_out[size_t(t_base + col + 1u) * num_experts + e8] = acc[nt][3];
            }
        }
    }
#else
    (void)x_norm; (void)router_gate_f16; (void)logits_out; (void)dim; (void)num_experts; (void)batch;
#endif
}

__global__ void twindragon_moe_router_topk_from_logits(
    const float* __restrict__ logits_in,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    MoeRouterParams p
) {
    const uint32_t tok   = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_exp = p.num_experts;
    const float* l_tok = logits_in + size_t(tok) * n_exp;
    const float NEG_INF = -3.402823466e+38f;

    if (blockDim.x == 32u) {
        const uint32_t e0 = lane * 4u;
        float v0 = (e0 + 0u < n_exp) ? l_tok[e0 + 0u] : NEG_INF;
        float v1 = (e0 + 1u < n_exp) ? l_tok[e0 + 1u] : NEG_INF;
        float v2 = (e0 + 2u < n_exp) ? l_tok[e0 + 2u] : NEG_INF;
        float v3 = (e0 + 3u < n_exp) ? l_tok[e0 + 3u] : NEG_INF;

        float max_l = warp_max(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        float p0 = (e0 + 0u < n_exp) ? expf(v0 - max_l) : 0.0f;
        float p1 = (e0 + 1u < n_exp) ? expf(v1 - max_l) : 0.0f;
        float p2 = (e0 + 2u < n_exp) ? expf(v2 - max_l) : 0.0f;
        float p3 = (e0 + 3u < n_exp) ? expf(v3 - max_l) : 0.0f;
        float inv_sum = 1.0f / warp_sum((p0 + p1) + (p2 + p3));
        p0 = (e0 + 0u < n_exp) ? (p0 * inv_sum) : NEG_INF;
        p1 = (e0 + 1u < n_exp) ? (p1 * inv_sum) : NEG_INF;
        p2 = (e0 + 2u < n_exp) ? (p2 * inv_sum) : NEG_INF;
        p3 = (e0 + 3u < n_exp) ? (p3 * inv_sum) : NEG_INF;

        uint32_t my_top_id = 0u;
        float my_top_w = 0.0f;
        for (uint32_t slot = 0u; slot < p.top_k; ++slot) {
            float best_p = p0; uint32_t best_e = e0;
            if (p1 > best_p) { best_p = p1; best_e = e0 + 1u; }
            if (p2 > best_p) { best_p = p2; best_e = e0 + 2u; }
            if (p3 > best_p) { best_p = p3; best_e = e0 + 3u; }

            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
                uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_p || (ov == best_p && oe < best_e)) { best_p = ov; best_e = oe; }
            }
            uint32_t win_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
            float    win_p = __shfl_sync(0xFFFFFFFFu, best_p, 0);
            if (lane == slot) { my_top_id = win_e; my_top_w = win_p; }
            if (e0 + 0u == win_e) p0 = NEG_INF;
            if (e0 + 1u == win_e) p1 = NEG_INF;
            if (e0 + 2u == win_e) p2 = NEG_INF;
            if (e0 + 3u == win_e) p3 = NEG_INF;
        }

        size_t out_base = size_t(tok) * p.top_k;
        finalize_moe_topk_warp(
            lane, p.top_k, p.norm_topk_prob, p.top_p, p.min_k,
            my_top_id, my_top_w,
            topk_ids + out_base, topk_weights + out_base
        );
        return;
    }

    __shared__ float sg_val[8];
    __shared__ uint32_t sg_idx[8];
    __shared__ uint32_t s_top_ids[32];
    __shared__ float s_top_w[32];

    float v = (tid < n_exp) ? l_tok[tid] : NEG_INF;
    float sm = warp_max(v);
    if (lane == 0u) sg_val[sg_id] = sm;
    __syncthreads();
    if (sg_id == 0u) {
        float m = warp_max((lane < 8u) ? sg_val[lane] : NEG_INF);
        if (lane == 0u) sg_val[0] = m;
    }
    __syncthreads();
    const float max_l = sg_val[0];

    float p_val = (tid < n_exp) ? expf(v - max_l) : 0.0f;
    float ss = warp_sum(p_val);
    if (lane == 0u) sg_val[sg_id] = ss;
    __syncthreads();
    if (sg_id == 0u) {
        float s = warp_sum((lane < 8u) ? sg_val[lane] : 0.0f);
        if (lane == 0u) sg_val[0] = s;
    }
    __syncthreads();
    const float inv_sum = 1.0f / sg_val[0];
    float my_p = (tid < n_exp) ? (p_val * inv_sum) : NEG_INF;

    for (uint32_t slot = 0u; slot < p.top_k; ++slot) {
        float best_p = my_p; uint32_t best_e = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
            uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_p || (ov == best_p && oe < best_e)) { best_p = ov; best_e = oe; }
        }
        if (lane == 0u) { sg_val[sg_id] = best_p; sg_idx[sg_id] = best_e; }
        __syncthreads();
        if (sg_id == 0u) {
            float v2 = (lane < 8u) ? sg_val[lane] : NEG_INF;
            uint32_t i2 = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, v2, off);
                uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, i2, off);
                if (ov > v2 || (ov == v2 && oe < i2)) { v2 = ov; i2 = oe; }
            }
            if (lane == 0u) { s_top_w[slot] = v2; s_top_ids[slot] = i2; }
        }
        __syncthreads();
        if (tid == s_top_ids[slot]) my_p = NEG_INF;
    }

    if (sg_id == 0u) {
        size_t out_base = size_t(tok) * p.top_k;
        finalize_moe_topk_warp(
            lane, p.top_k, p.norm_topk_prob, p.top_p, p.min_k,
            (lane < p.top_k) ? s_top_ids[lane] : 0xFFFFFFFFu,
            (lane < p.top_k) ? s_top_w[lane] : 0.0f,
            topk_ids + out_base, topk_weights + out_base
        );
    }
}

// Single-kernel decode fusion for MoE (batch == 1, num_experts <= 128, dim % 128 == 0):
//   - Blocks [0 .. num_experts - 1]: parallel router matvec across all SMs; last finishing
//     block (via atomicAdd on self-resetting d_counter) runs 1-warp softmax + Top-K inline!
//   - Block [num_experts]: fused RMSNorm + RHT-64 + Quantization into (x_q8, x_scales).
// Collapses 3 kernels + 2 stream events into ONE CUDA Graph node!
__global__ void twindragon_moe_norm_quant_router_topk(
    const float* __restrict__ h,
    const float* __restrict__ norm_w,
    const int8_t* __restrict__ signs,
    const __half* __restrict__ router_gate_f16,
    float* __restrict__ x_norm_out,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    float* __restrict__ router_logits,
    uint32_t* __restrict__ d_counter,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    FusedRmsRhtMoeRouterParams p
) {
    const uint32_t tid   = threadIdx.x; // 128 threads (4 warps)
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t dim   = p.dim;
    const uint32_t d4    = dim >> 2;

    if (blockIdx.x == p.num_experts) {
        // Block num_experts: Zero-barrier float4 warp-register RMSNorm + RHT-64 + Quant!
        // Each warp processes 128 elements (32 lanes * float4) with 0 shared mem & 0 loop barriers.
        const float4* h4 = reinterpret_cast<const float4*>(h);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        float ss = 0.0f;
        for (uint32_t i = tid; i < d4; i += 128u) {
            float4 hv = h4[i];
            ss += dot4(hv, hv);
        }
        ss = warp_sum(ss);
        __shared__ float sg_buf[4];
        if (lane == 0u) sg_buf[sg_id] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf(((sg_buf[0] + sg_buf[1]) + (sg_buf[2] + sg_buf[3])) / float(dim) + p.eps);

        const uint32_t n_tiles = dim >> 7; // dim / 128 (each warp handles 1 full 128-elem tile!)
        for (uint32_t tile = sg_id; tile < n_tiles; tile += 4u) {
            const uint32_t base4 = tile * 32u + lane;
            float4 v = h4[base4];
            float4 wv = w4[base4];
            v.x = v.x * inv_rms * wv.x;
            v.y = v.y * inv_rms * wv.y;
            v.z = v.z * inv_rms * wv.z;
            v.w = v.w * inv_rms * wv.w;
            if (p.write_norm != 0u) {
                reinterpret_cast<float4*>(x_norm_out)[base4] = v;
            }
            if (p.has_rht != 0u) {
                char4 sg = reinterpret_cast<const char4*>(signs)[base4];
                v.x *= float(sg.x); v.y *= float(sg.y); v.z *= float(sg.z); v.w *= float(sg.w);
                v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
                v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
                float4 p4 = warp_shfl_xor_f4(v, 1);
                v = ((lane & 1u) == 0u) ? make_float4(v.x + p4.x, v.y + p4.y, v.z + p4.z, v.w + p4.w)
                                        : make_float4(p4.x - v.x, p4.y - v.y, p4.z - v.z, p4.w - v.w);
                float4 p8 = warp_shfl_xor_f4(v, 2);
                v = ((lane & 2u) == 0u) ? make_float4(v.x + p8.x, v.y + p8.y, v.z + p8.z, v.w + p8.w)
                                        : make_float4(p8.x - v.x, p8.y - v.y, p8.z - v.z, p8.w - v.w);
                float4 p16 = warp_shfl_xor_f4(v, 4);
                v = ((lane & 4u) == 0u) ? make_float4(v.x + p16.x, v.y + p16.y, v.z + p16.z, v.w + p16.w)
                                        : make_float4(p16.x - v.x, p16.y - v.y, p16.z - v.z, p16.w - v.w);
                float4 p32 = warp_shfl_xor_f4(v, 8);
                v = ((lane & 8u) == 0u) ? make_float4(v.x + p32.x, v.y + p32.y, v.z + p32.z, v.w + p32.w)
                                        : make_float4(p32.x - v.x, p32.y - v.y, p32.z - v.z, p32.w - v.w);
                v.x *= 0.125f; v.y *= 0.125f; v.z *= 0.125f; v.w *= 0.125f;
            }
            float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            float sc = td_warp128_group_scale(
                local_max, lane, tile, p.group_elems, p.qmax,
                x_scales, p.num_groups
            );
            char4 q4_out;
            if (sc > 1e-15f) {
                float inv_sc = 1.0f / sc;
                q4_out.x = static_cast<signed char>(__float2int_rn(clampf(v.x * inv_sc, -p.qmax, p.qmax)));
                q4_out.y = static_cast<signed char>(__float2int_rn(clampf(v.y * inv_sc, -p.qmax, p.qmax)));
                q4_out.z = static_cast<signed char>(__float2int_rn(clampf(v.z * inv_sc, -p.qmax, p.qmax)));
                q4_out.w = static_cast<signed char>(__float2int_rn(clampf(v.w * inv_sc, -p.qmax, p.qmax)));
            } else {
                q4_out = make_char4(0, 0, 0, 0);
            }
            reinterpret_cast<char4*>(x_q8)[base4] = q4_out;
        }
        return;
    }

    // Blocks [0 .. num_experts - 1]: parallel FP16 router matvec (2x less HBM bandwidth!)
    const uint32_t e = blockIdx.x;
    const float4* h4 = reinterpret_cast<const float4*>(h);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    const uint2*  r4 = reinterpret_cast<const uint2*>(router_gate_f16 + size_t(e) * dim);

    float ss = 0.0f, acc = 0.0f;
    for (uint32_t i = tid; i < d4; i += 128u) {
        float4 hv = h4[i];
        float4 wv = w4[i];
        uint2  rh = r4[i];
        float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&rh.x));
        float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&rh.y));
        ss  += dot4(hv, hv);
        acc += dot4(make_float4(hv.x * wv.x, hv.y * wv.y, hv.z * wv.z, hv.w * wv.w), make_float4(r0.x, r0.y, r1.x, r1.y));
    }
    ss  = warp_sum(ss);
    acc = warp_sum(acc);

    __shared__ float sg_ss[4], sg_acc[4];
    __shared__ uint32_t s_is_last;
    if (lane == 0u) { sg_ss[sg_id] = ss; sg_acc[sg_id] = acc; }
    __syncthreads();

    if (tid == 0u) {
        float tot_ss  = (sg_ss[0] + sg_ss[1]) + (sg_ss[2] + sg_ss[3]);
        float tot_acc = (sg_acc[0] + sg_acc[1]) + (sg_acc[2] + sg_acc[3]);
        float inv_rms = rsqrtf(tot_ss / float(dim) + p.eps);
        router_logits[e] = tot_acc * inv_rms;
        __threadfence();
        uint32_t done = atomicAdd(d_counter, 1u) + 1u;
        if (done == p.num_experts) {
            *d_counter = 0u;
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();

    if (s_is_last != 0u && sg_id == 0u) {
        const uint32_t n_exp = p.num_experts;
        const float NEG_INF = -3.402823466e+38f;
        const uint32_t e0 = lane * 4u;
        float v0 = (e0 + 0u < n_exp) ? __ldcg(&router_logits[e0 + 0u]) : NEG_INF;
        float v1 = (e0 + 1u < n_exp) ? __ldcg(&router_logits[e0 + 1u]) : NEG_INF;
        float v2 = (e0 + 2u < n_exp) ? __ldcg(&router_logits[e0 + 2u]) : NEG_INF;
        float v3 = (e0 + 3u < n_exp) ? __ldcg(&router_logits[e0 + 3u]) : NEG_INF;

        float max_l = warp_max(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        float p0 = (e0 + 0u < n_exp) ? expf(v0 - max_l) : 0.0f;
        float p1 = (e0 + 1u < n_exp) ? expf(v1 - max_l) : 0.0f;
        float p2 = (e0 + 2u < n_exp) ? expf(v2 - max_l) : 0.0f;
        float p3 = (e0 + 3u < n_exp) ? expf(v3 - max_l) : 0.0f;
        float inv_sum = 1.0f / warp_sum((p0 + p1) + (p2 + p3));
        p0 = (e0 + 0u < n_exp) ? (p0 * inv_sum) : NEG_INF;
        p1 = (e0 + 1u < n_exp) ? (p1 * inv_sum) : NEG_INF;
        p2 = (e0 + 2u < n_exp) ? (p2 * inv_sum) : NEG_INF;
        p3 = (e0 + 3u < n_exp) ? (p3 * inv_sum) : NEG_INF;

        uint32_t my_top_id = 0u;
        float my_top_w = 0.0f;
        for (uint32_t slot = 0u; slot < p.top_k; ++slot) {
            float best_p = p0; uint32_t best_e = e0;
            if (p1 > best_p) { best_p = p1; best_e = e0 + 1u; }
            if (p2 > best_p) { best_p = p2; best_e = e0 + 2u; }
            if (p3 > best_p) { best_p = p3; best_e = e0 + 3u; }

            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
                uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_p || (ov == best_p && oe < best_e)) { best_p = ov; best_e = oe; }
            }
            uint32_t win_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
            float    win_p = __shfl_sync(0xFFFFFFFFu, best_p, 0);
            if (lane == slot) { my_top_id = win_e; my_top_w = win_p; }
            if (e0 + 0u == win_e) p0 = NEG_INF;
            if (e0 + 1u == win_e) p1 = NEG_INF;
            if (e0 + 2u == win_e) p2 = NEG_INF;
            if (e0 + 3u == win_e) p3 = NEG_INF;
        }

        finalize_moe_topk_warp(
            lane, p.top_k, p.norm_topk_prob, p.top_p, p.min_k,
            my_top_id, my_top_w,
            topk_ids, topk_weights
        );
    }
}

__global__ void twindragon_rmsnorm_rht64_quant_moe_router(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int8_t* __restrict__ signs,
    const float* __restrict__ router_gate,
    float* __restrict__ x_norm_out,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    FusedRmsRhtMoeRouterParams p
) {
    extern __shared__ float s_buf[];
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t d4  = dim >> 2;
    const uint32_t n_exp = p.num_experts;

    const float* x_tok = x + size_t(tok) * dim;
    float* x_norm_tok  = x_norm_out + size_t(tok) * dim;
    int8_t* x_q8_tok   = x_q8 + size_t(tok) * dim;
    float* x_sc_tok    = x_scales + size_t(tok) * p.num_groups;

    __shared__ float sg_sums[8];
    __shared__ float sg_amax[2][8];
    __shared__ float s_logits[256];
    __shared__ float sg_val[8];
    __shared__ uint32_t sg_idx[8];
    __shared__ uint32_t s_top_ids[32];
    __shared__ float s_top_w[32];

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float v = x_tok[i];
        s_buf[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0u) sg_sums[sg_id] = ss;
    __syncthreads();

    if (sg_id == 0u) {
        float total = warp_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + p.eps);
    }
    __syncthreads();

    const float inv_rms = sg_sums[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        float val = s_buf[i] * inv_rms * w[i];
        s_buf[i] = val;
        if (p.write_norm != 0u) x_norm_tok[i] = val;
    }
    __syncthreads();

    const float4* s4 = reinterpret_cast<const float4*>(s_buf);
    for (uint32_t e = sg_id; e < n_exp; e += 8u) {
        const float4* r4 = reinterpret_cast<const float4*>(router_gate + size_t(e) * dim);
        float acc = 0.0f;
        for (uint32_t i = lane; i < d4; i += 32u) acc += dot4(s4[i], r4[i]);
        float val = warp_sum(acc);
        if (lane == 0u) s_logits[e] = val;
    }
    __syncthreads();

    const float NEG_INF = -3.402823466e+38f;
    float rv = (tid < n_exp) ? s_logits[tid] : NEG_INF;
    float rmax = warp_max(rv);
    if (lane == 0u) sg_val[sg_id] = rmax;
    __syncthreads();
    if (sg_id == 0u) {
        float m = warp_max((lane < 8u) ? sg_val[lane] : NEG_INF);
        if (lane == 0u) sg_val[0] = m;
    }
    __syncthreads();
    const float max_l = sg_val[0];

    float p_val = (tid < n_exp) ? expf(rv - max_l) : 0.0f;
    float rsum = warp_sum(p_val);
    if (lane == 0u) sg_val[sg_id] = rsum;
    __syncthreads();
    if (sg_id == 0u) {
        float s = warp_sum((lane < 8u) ? sg_val[lane] : 0.0f);
        if (lane == 0u) sg_val[0] = s;
    }
    __syncthreads();
    const float inv_sum = 1.0f / sg_val[0];
    float my_p = (tid < n_exp) ? (p_val * inv_sum) : NEG_INF;

    for (uint32_t slot = 0u; slot < p.top_k; ++slot) {
        float best_p = my_p; uint32_t best_e = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
            uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_p || (ov == best_p && oe < best_e)) { best_p = ov; best_e = oe; }
        }
        if (lane == 0u) { sg_val[sg_id] = best_p; sg_idx[sg_id] = best_e; }
        __syncthreads();
        if (sg_id == 0u) {
            float v2 = (lane < 8u) ? sg_val[lane] : NEG_INF;
            uint32_t i2 = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, v2, off);
                uint32_t oe = __shfl_down_sync(0xFFFFFFFFu, i2, off);
                if (ov > v2 || (ov == v2 && oe < i2)) { v2 = ov; i2 = oe; }
            }
            if (lane == 0u) { s_top_w[slot] = v2; s_top_ids[slot] = i2; }
        }
        __syncthreads();
        if (tid == s_top_ids[slot]) my_p = NEG_INF;
    }

    if (sg_id == 0u) {
        size_t out_base = size_t(tok) * p.top_k;
        finalize_moe_topk_warp(
            lane, p.top_k, p.norm_topk_prob, p.top_p, p.min_k,
            (lane < p.top_k) ? s_top_ids[lane] : 0xFFFFFFFFu,
            (lane < p.top_k) ? s_top_w[lane] : 0.0f,
            topk_ids + out_base, topk_weights + out_base
        );
    }

    const uint32_t n_tiles = (dim + 255u) >> 8;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        uint32_t idx = (t << 8) + tid;
        bool active = (idx < dim);
        float val = active ? s_buf[idx] : 0.0f;
        if (p.has_rht != 0u) {
            if (active) val *= float(signs[idx]);
            float b1  = __shfl_xor_sync(0xFFFFFFFFu, val, 1);  val = ((lane & 1u)  == 0u) ? (val + b1)  : (b1  - val);
            float b2  = __shfl_xor_sync(0xFFFFFFFFu, val, 2);  val = ((lane & 2u)  == 0u) ? (val + b2)  : (b2  - val);
            float b4  = __shfl_xor_sync(0xFFFFFFFFu, val, 4);  val = ((lane & 4u)  == 0u) ? (val + b4)  : (b4  - val);
            float b8  = __shfl_xor_sync(0xFFFFFFFFu, val, 8);  val = ((lane & 8u)  == 0u) ? (val + b8)  : (b8  - val);
            float b16 = __shfl_xor_sync(0xFFFFFFFFu, val, 16); val = ((lane & 16u) == 0u) ? (val + b16) : (b16 - val);
            if (active) s_buf[idx] = val;
            __syncthreads();
            float b32 = active ? s_buf[idx ^ 32u] : 0.0f;
            val = ((tid & 32u) == 0u) ? (val + b32) : (b32 - val);
            val *= 0.125f;
        }
        if (p.group_elems == 32u) {
            float amax = warp_max(fabsf(val));
            float sc = amax / p.qmax;
            if (active) {
                uint32_t gid = t * 8u + sg_id;
                if (lane == 0u && gid < p.num_groups) x_sc_tok[gid] = sc;
                int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
                x_q8_tok[idx] = static_cast<int8_t>(q);
            }
        } else if (p.group_elems == 64u) {
            uint32_t pp = t & 1u;
            float sm = warp_max(fabsf(val));
            if (lane == 0u) sg_amax[pp][sg_id] = sm;
            __syncthreads();
            uint32_t hb = sg_id & 6u;
            float amax = fmaxf(sg_amax[pp][hb + 0u], sg_amax[pp][hb + 1u]);
            float sc = amax / p.qmax;
            if (active) {
                uint32_t gid = t * 4u + (tid >> 6);
                if ((tid & 63u) == 0u && gid < p.num_groups) x_sc_tok[gid] = sc;
                int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
                x_q8_tok[idx] = static_cast<int8_t>(q);
            }
        } else {
            uint32_t pp = t & 1u;
            float sm = warp_max(fabsf(val));
            if (lane == 0u) sg_amax[pp][sg_id] = sm;
            __syncthreads();
            uint32_t hb = sg_id & 4u;
            float amax = fmaxf(fmaxf(sg_amax[pp][hb + 0u], sg_amax[pp][hb + 1u]),
                               fmaxf(sg_amax[pp][hb + 2u], sg_amax[pp][hb + 3u]));
            float sc = amax / p.qmax;
            if (active) {
                uint32_t gid = t * 2u + (tid >> 7);
                if ((tid & 127u) == 0u && gid < p.num_groups) x_sc_tok[gid] = sc;
                int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
                x_q8_tok[idx] = static_cast<int8_t>(q);
            }
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_gate_up_matvec(
    const uint8_t* __restrict__ gate_data,
    const __half* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_data,
    const __half* __restrict__ up_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ topk_ids,
    float* __restrict__ out_gate,
    float* __restrict__ out_up,
    HTwistMoeGateUpParams p
) {
    __shared__ DecodePolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(threadIdx.x, 64u);
        __syncthreads();
    }
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t row0  = blockIdx.x * 4u + sg_id * 2u;
    if (row0 >= p.rows) return;
    const uint32_t row1 = row0 + 1u;
    const bool has_row1 = (row1 < p.rows);

    const uint32_t pair = blockIdx.z;
    const uint32_t tok  = pair / p.top_k;
    const uint32_t e    = topk_ids[pair];
    if (e == 0xFFFFFFFFu) return;

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;

    const int32_t* x4_tok  = x4 + size_t(tok) * td_x4_stride(ng, p.groups_per_block);
    const float*   xsc_tok = x_scales + size_t(tok) * ng;
    const uint32_t sb_off = lane >> 3;
    const uint32_t g      = lane & 7u;

    if (blockIdx.y == 0u && out_gate != out_up) {
        const uint8_t* g_base = gate_data + size_t(e) * p.data_stride;
        const __half*  g_sc   = gate_scales + size_t(e) * p.scale_stride;
        const uint8_t* u_base = up_data + size_t(e) * p.data_stride;
        const __half*  u_sc   = up_scales + size_t(e) * p.scale_stride;

        const uint8_t* g0_ptr = g_base + size_t(row0) * nb * stride;
        const uint8_t* g1_ptr = has_row1 ? (g0_ptr + size_t(nb) * stride) : g0_ptr;
        const uint8_t* u0_ptr = u_base + size_t(row0) * nb * stride;
        const uint8_t* u1_ptr = has_row1 ? (u0_ptr + size_t(nb) * stride) : u0_ptr;

        const __half* gsc0 = g_sc + size_t(row0) * ng;
        const __half* gsc1 = has_row1 ? (gsc0 + ng) : gsc0;
        const __half* usc0 = u_sc + size_t(row0) * ng;
        const __half* usc1 = has_row1 ? (usc0 + ng) : usc0;

        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint32_t b = sb_off; b < nb; b += 4u) {
            uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
            if (g_idx >= ng) continue;
            size_t boff = size_t(b) * stride;
            const int32_t* xb = x4_tok + (b * 64u + g * 8u);
            int32_t sg0, sg1, su0, su1;
            htwist_block_dot4<K_BITS>(g0_ptr + boff, g1_ptr + boff, u0_ptr + boff, u1_ptr + boff, xb, g, sg0, sg1, su0, su1, s_poly.ptr());

            float x_sc = xsc_tok[g_idx];
            ag0 = fmaf(float(sg0), __half2float(gsc0[g_idx]) * x_sc, ag0);
            ag1 = fmaf(float(sg1), __half2float(gsc1[g_idx]) * x_sc, ag1);
            au0 = fmaf(float(su0), __half2float(usc0[g_idx]) * x_sc, au0);
            au1 = fmaf(float(su1), __half2float(usc1[g_idx]) * x_sc, au1);
        }

        float tg0 = warp_sum(ag0), tg1 = warp_sum(ag1);
        float tu0 = warp_sum(au0), tu1 = warp_sum(au1);
        if (lane == 0u) {
            size_t poff = size_t(pair) * p.rows;
            if (p.fuse_silu != 0u) {
                out_gate[poff + row0] = (tg0 / (1.0f + expf(-tg0))) * tu0;
                if (has_row1) out_gate[poff + row1] = (tg1 / (1.0f + expf(-tg1))) * tu1;
            } else {
                out_gate[poff + row0] = tg0;
                out_up[poff + row0]   = tu0;
                if (has_row1) {
                    out_gate[poff + row1] = tg1;
                    out_up[poff + row1]   = tu1;
                }
            }
        }
        return;
    }

    const uint8_t* base_data = gate_data + size_t(e) * p.data_stride;
    const __half*  base_sc   = gate_scales + size_t(e) * p.scale_stride;
    float* out_buf = out_gate + size_t(pair) * p.rows;

    const uint8_t* row0_ptr = base_data + size_t(row0) * nb * stride;
    const uint8_t* row1_ptr = has_row1 ? (row0_ptr + size_t(nb) * stride) : row0_ptr;
    const __half*  sc_row0  = base_sc + size_t(row0) * ng;
    const __half*  sc_row1  = has_row1 ? (sc_row0 + ng) : sc_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = sb_off; b < nb; b += 4u) {
        uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        if (g_idx >= ng) continue;
        const uint8_t* blk0 = row0_ptr + size_t(b) * stride;
        const uint8_t* blk1 = row1_ptr + size_t(b) * stride;
        const int32_t* xb   = x4_tok + (b * 64u + g * 8u);
        int32_t s0, s1;
        htwist_block_dot2<K_BITS>(blk0, blk1, xb, g, s0, s1, s_poly.ptr());
        float x_sc = xsc_tok[g_idx];
        acc0 = fmaf(float(s0), __half2float(sc_row0[g_idx]) * x_sc, acc0);
        acc1 = fmaf(float(s1), __half2float(sc_row1[g_idx]) * x_sc, acc1);
    }
    float tot0 = warp_sum(acc0), tot1 = warp_sum(acc1);
    if (lane == 0u) {
        out_buf[row0] = tot0;
        if (has_row1) out_buf[row1] = tot1;
    }
}

__global__ void twindragon_moe_swiglu_rht64_quant_x(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const int8_t* __restrict__ down_signs,
    const uint32_t* __restrict__ topk_ids,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_scales,
    MoeSwiGluQuantParams p
) {
    const uint32_t tile = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t base = tile * 128u;
    if (base >= p.cols) return;

    const uint32_t e = topk_ids[pair];
    if (e == 0xFFFFFFFFu) return;

    const bool valid = (base + tid) < p.cols;
    const size_t pair_off = size_t(pair) * p.cols;
    float g = valid ? gate[pair_off + base + tid] : 0.0f;
    float val = valid ? (up ? ((g / (1.0f + expf(-g))) * up[pair_off + base + tid]) : g) : 0.0f;

    if (p.has_rht != 0u) {
        const int8_t* e_signs = down_signs + size_t(e) * p.cols;
        val *= valid ? float(e_signs[base + tid]) : 0.0f;
        float b1  = __shfl_xor_sync(0xFFFFFFFFu, val, 1);  val = ((lane & 1u)  == 0u) ? (val + b1)  : (b1  - val);
        float b2  = __shfl_xor_sync(0xFFFFFFFFu, val, 2);  val = ((lane & 2u)  == 0u) ? (val + b2)  : (b2  - val);
        float b4  = __shfl_xor_sync(0xFFFFFFFFu, val, 4);  val = ((lane & 4u)  == 0u) ? (val + b4)  : (b4  - val);
        float b8  = __shfl_xor_sync(0xFFFFFFFFu, val, 8);  val = ((lane & 8u)  == 0u) ? (val + b8)  : (b8  - val);
        float b16 = __shfl_xor_sync(0xFFFFFFFFu, val, 16); val = ((lane & 16u) == 0u) ? (val + b16) : (b16 - val);
        __shared__ float s_buf[128];
        s_buf[tid] = val;
        __syncthreads();
        float b32 = s_buf[tid ^ 32u];
        val = ((tid & 32u) == 0u) ? (val + b32) : (b32 - val);
        val *= 0.125f;
    }

    int8_t* q8_dst = x_q8 + pair_off;
    float* sc_dst  = x_scales + size_t(pair) * p.num_groups;

    if (p.group_elems == 32u) {
        float amax = warp_max(fabsf(val));
        float sc = amax / p.qmax;
        uint32_t gid = tile * 4u + sg_id;
        if (lane == 0u && gid < p.num_groups) sc_dst[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_dst[base + tid] = static_cast<int8_t>(q);
        }
    } else if (p.group_elems == 64u) {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        uint32_t half = tid >> 6;
        float amax = fmaxf(sg_amax[half * 2u], sg_amax[half * 2u + 1u]);
        float sc = amax / p.qmax;
        uint32_t gid = tile * 2u + half;
        if ((tid & 63u) == 0u && gid < p.num_groups) sc_dst[gid] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_dst[base + tid] = static_cast<int8_t>(q);
        }
    } else {
        float sg_max = warp_max(fabsf(val));
        __shared__ float sg_amax[4];
        if (lane == 0u) sg_amax[sg_id] = sg_max;
        __syncthreads();
        float amax = fmaxf(fmaxf(sg_amax[0], sg_amax[1]), fmaxf(sg_amax[2], sg_amax[3]));
        float sc = amax / p.qmax;
        if (tid == 0u && tile < p.num_groups) sc_dst[tile] = sc;
        if (valid) {
            int q = (sc > 1e-15f) ? __float2int_rn(clampf(val / sc, -p.qmax, p.qmax)) : 0;
            q8_dst[base + tid] = static_cast<int8_t>(q);
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_down_reduce(
    const uint8_t* __restrict__ down_data,
    const __half* __restrict__ down_scales,
    const int32_t* __restrict__ moe_x4,
    const float* __restrict__ moe_x_scales,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ h_out,
    HTwistMoeDownParams p
) {
    __shared__ DecodePolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(threadIdx.x, 64u);
        __syncthreads();
    }
    const uint32_t sg_id = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t row0  = blockIdx.x * 4u + sg_id * 2u;
    if (row0 >= p.rows) return;
    const uint32_t row1 = row0 + 1u;
    const bool h1 = (row1 < p.rows);
    const uint32_t tok = blockIdx.y;
    const uint32_t n_esplits = gridDim.z;
    const uint32_t esplit    = blockIdx.z;
    const uint32_t s_per     = (p.top_k + n_esplits - 1u) / n_esplits;
    const uint32_t s_start   = esplit * s_per;
    const uint32_t s_end     = (s_start + s_per < p.top_k) ? (s_start + s_per) : p.top_k;
    if (s_start >= s_end) return;

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const size_t row_bytes = size_t(nb) * stride;
    const uint32_t sb_off = lane >> 3;
    const uint32_t g      = lane & 7u;

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t slot = s_start; slot < s_end; ++slot) {
        const uint32_t pair = tok * p.top_k + slot;
        const uint32_t e = topk_ids[pair];
        if (e == 0xFFFFFFFFu) continue;

        const float w = topk_weights[pair];
        const uint8_t* exp_data = down_data + size_t(e) * p.data_stride;
        const __half*  exp_sc   = down_scales + size_t(e) * p.scale_stride;
        const uint8_t* r0_base  = exp_data + size_t(row0) * row_bytes;
        const uint8_t* r1_base  = h1 ? (r0_base + row_bytes) : r0_base;
        const __half*  sc0      = exp_sc + size_t(row0) * ng;
        const __half*  sc1      = h1 ? (sc0 + ng) : sc0;
        const int32_t* x4_pair  = moe_x4 + size_t(pair) * td_x4_stride(ng, p.groups_per_block);
        const float*   xsc_pair = moe_x_scales + size_t(pair) * ng;

        for (uint32_t b = sb_off; b < nb; b += 4u) {
            uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
            if (g_idx >= ng) continue;
            size_t boff = size_t(b) * stride;
            const int32_t* xb = x4_pair + (b * 64u + g * 8u);
            int32_t s0, s1;
            htwist_block_dot2<K_BITS>(r0_base + boff, r1_base + boff, xb, g, s0, s1, s_poly.ptr());

            float wx = w * xsc_pair[g_idx];
            tot0 = fmaf(float(s0), __half2float(sc0[g_idx]) * wx, tot0);
            tot1 = fmaf(float(s1), __half2float(sc1[g_idx]) * wx, tot1);
        }
    }

    float out0 = warp_sum(tot0);
    float out1 = warp_sum(tot1);
    if (lane == 0u) {
        size_t dst = size_t(tok) * p.rows;
        if (n_esplits > 1u) {
            atomicAdd(&h_out[dst + row0], out0);
            if (h1) atomicAdd(&h_out[dst + row1], out1);
        } else {
            h_out[dst + row0] += out0;
            if (h1) h_out[dst + row1] += out1;
        }
    }
}

__global__ void twindragon_sigmoid_gate_add(
    const float* __restrict__ x_norm,
    const float* __restrict__ gate_w,
    const float* __restrict__ shared_out,
    float* __restrict__ h_out,
    SigmoidGateAddParams p
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t dim = p.dim;
    const float* x_tok = x_norm + size_t(tok) * dim;
    const float* s_tok = shared_out + size_t(tok) * dim;
    float* h_tok       = h_out + size_t(tok) * dim;

    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) acc = fmaf(x_tok[i], gate_w[i], acc);
    acc = warp_sum(acc);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = acc;
    __syncthreads();
    if (sg_id == 0u) {
        float z = warp_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = 1.0f / (1.0f + expf(-z));
    }
    __syncthreads();

    const float scale = sg_sums[0];
    for (uint32_t i = tid; i < dim; i += 256u) h_tok[i] = fmaf(scale, s_tok[i], h_tok[i]);
}

__global__ void twindragon_moe_bucket_tokens(
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t* __restrict__ expert_offsets,
    uint32_t* __restrict__ expert_counts,
    uint32_t* __restrict__ bucket_pairs,
    uint32_t* __restrict__ tile_expert,
    uint32_t* __restrict__ tile_tbase,
    uint32_t* __restrict__ d_num_tiles,
    MoeBucketParams p
) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_counts[256];
    __shared__ uint32_t s_cursor[256];
    __shared__ uint32_t s_keep[256];

    s_counts[tid] = 0u;
    s_keep[tid] = 1u;
    __syncthreads();

    for (uint32_t i = tid; i < p.pairs; i += 256u) {
        uint32_t e = topk_ids[i];
        if (e < p.num_experts) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    // Optional MoE-Spec unique-expert budget cap (strictly opt-in: expert_budget == 0 is lossless!)
    if (p.expert_budget > 0u && p.expert_budget < p.num_experts) {
        __shared__ float s_score[256];
        s_score[tid] = 0.0f;
        __syncthreads();
        if (tid == 0u) {
            uint32_t active = 0u;
            for (uint32_t e = 0u; e < p.num_experts; ++e) {
                s_keep[e] = 0u;
                if (s_counts[e] > 0u) active += 1u;
            }
            if (active <= p.expert_budget) {
                for (uint32_t e = 0u; e < p.num_experts; ++e) s_keep[e] = 1u;
            } else {
                for (uint32_t i = 0u; i < p.pairs; ++i) {
                    uint32_t e = topk_ids[i];
                    if (e < p.num_experts) {
                        s_score[e] += topk_weights[i];
                    }
                }
                for (uint32_t b = 0u; b < p.expert_budget; ++b) {
                    float best_s = -1.0f;
                    uint32_t best_e = 0xFFFFFFFFu;
                    for (uint32_t e = 0u; e < p.num_experts; ++e) {
                        if (s_keep[e] == 0u && s_counts[e] > 0u) {
                            if (s_score[e] > best_s) {
                                best_s = s_score[e];
                                best_e = e;
                            }
                        }
                    }
                    if (best_e < p.num_experts) s_keep[best_e] = 1u;
                }
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < p.pairs; i += 256u) {
            uint32_t e = topk_ids[i];
            if (e < p.num_experts && s_keep[e] == 0u) {
                topk_ids[i] = 0xFFFFFFFFu;
                topk_weights[i] = 0.0f;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t e = 0u; e < p.num_experts; ++e) {
            uint32_t c = (s_keep[e] != 0u) ? s_counts[e] : 0u;
            expert_offsets[e] = acc;
            expert_counts[e]  = c;
            s_cursor[e]       = acc;
            acc += c;
            for (uint32_t tb = 0u; tb < c; tb += p.tile_n_step) {
                tile_expert[n_tiles] = e;
                tile_tbase[n_tiles]  = tb;
                ++n_tiles;
            }
        }
        d_num_tiles[0] = n_tiles;
    }
    __syncthreads();

    for (uint32_t i = tid; i < p.pairs; i += 256u) {
        uint32_t e = topk_ids[i];
        if (e < p.num_experts) {
            uint32_t dst = atomicAdd(&s_cursor[e], 1u);
            bucket_pairs[dst] = i;
        }
    }
}

// =============================================================================
// 7C. INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
//     Zero-W-smem MoE Prefill (64x16 per block = 4 warps = 128 threads)
// =============================================================================

template <uint32_t K_BITS, bool N16>
__device__ __forceinline__ void imma_run_chunk_16(
    const uint8_t* __restrict__ row0_ptr,
    const uint8_t* __restrict__ row8_ptr,
    const __half*  __restrict__ sc_row0,
    const __half*  __restrict__ sc_row8,
    bool ok0, bool ok8,
    const int32_t (&s_x)[16][132],
    const float   (&s_xsc)[16][16],
    uint32_t b_base, uint32_t b_cnt, uint32_t stride, uint32_t gpb,
    uint32_t grp, uint32_t c4, uint32_t col0, uint32_t col1,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7,
    uint32_t lane = 0u, uint32_t f24_reg = 0u, const uint32_t* s_f600 = nullptr, uint32_t ng = 0xFFFFFFFFu
) {
    if (gpb == 2u) {
        for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
            const uint32_t b = b_base + b_loc;
            const uint8_t* blk0 = ok0 ? (row0_ptr + size_t(b) * stride) : row0_ptr;
            const uint8_t* blk8 = ok8 ? (row8_ptr + size_t(b) * stride) : row8_ptr;
            #pragma unroll
            for (uint32_t gh = 0u; gh < 2u; ++gh) {
                const uint32_t g_idx = b * 2u + gh;
                if (g_idx >= ng) break;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t g = gh * 4u + sub;
                    uint32_t a0, a1, a2, a3;
                    unpack_w32_i8_pair<K_BITS>(blk0, g, c4, a0, a2, lane, f24_reg, s_f600);
                    unpack_w32_i8_pair<K_BITS>(blk8, g, c4, a1, a3, lane, f24_reg, s_f600);
                    const uint32_t x_off = b_loc * 64u + g * 8u;
                    uint32_t b0 = static_cast<uint32_t>(s_x[grp][x_off + c4]);
                    uint32_t b1 = static_cast<uint32_t>(s_x[grp][x_off + 4u + c4]);
                    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    if constexpr (N16) {
                        uint32_t b0h = static_cast<uint32_t>(s_x[8u + grp][x_off + c4]);
                        uint32_t b1h = static_cast<uint32_t>(s_x[8u + grp][x_off + 4u + c4]);
                        mma_s8_m16n8k32(e0, e1, e2, e3, a0, a1, a2, a3, b0h, b1h);
                    }
                }
                const uint32_t sc_loc = b_loc * 2u + gh;
                const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
                const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
                const float xsc0 = s_xsc[col0][sc_loc];
                const float xsc1 = s_xsc[col1][sc_loc];
                acc0 = fmaf(float(d0), wsc0 * xsc0, acc0);
                acc1 = fmaf(float(d1), wsc0 * xsc1, acc1);
                acc2 = fmaf(float(d2), wsc8 * xsc0, acc2);
                acc3 = fmaf(float(d3), wsc8 * xsc1, acc3);
                if constexpr (N16) {
                    const float xsc2 = s_xsc[col0 + 8u][sc_loc];
                    const float xsc3 = s_xsc[col1 + 8u][sc_loc];
                    acc4 = fmaf(float(e0), wsc0 * xsc2, acc4);
                    acc5 = fmaf(float(e1), wsc0 * xsc3, acc5);
                    acc6 = fmaf(float(e2), wsc8 * xsc2, acc6);
                    acc7 = fmaf(float(e3), wsc8 * xsc3, acc7);
                }
            }
        }
    } else if (gpb == 4u) {
        for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
            const uint32_t b = b_base + b_loc;
            const uint8_t* blk0 = ok0 ? (row0_ptr + size_t(b) * stride) : row0_ptr;
            const uint8_t* blk8 = ok8 ? (row8_ptr + size_t(b) * stride) : row8_ptr;
            #pragma unroll
            for (uint32_t gh = 0u; gh < 4u; ++gh) {
                const uint32_t g_idx = b * 4u + gh;
                if (g_idx >= ng) break;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t g = gh * 2u + sub;
                    uint32_t a0, a1, a2, a3;
                    unpack_w32_i8_pair<K_BITS>(blk0, g, c4, a0, a2, lane, f24_reg, s_f600);
                    unpack_w32_i8_pair<K_BITS>(blk8, g, c4, a1, a3, lane, f24_reg, s_f600);
                    const uint32_t x_off = b_loc * 64u + g * 8u;
                    uint32_t b0 = static_cast<uint32_t>(s_x[grp][x_off + c4]);
                    uint32_t b1 = static_cast<uint32_t>(s_x[grp][x_off + 4u + c4]);
                    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    if constexpr (N16) {
                        uint32_t b0h = static_cast<uint32_t>(s_x[8u + grp][x_off + c4]);
                        uint32_t b1h = static_cast<uint32_t>(s_x[8u + grp][x_off + 4u + c4]);
                        mma_s8_m16n8k32(e0, e1, e2, e3, a0, a1, a2, a3, b0h, b1h);
                    }
                }
                const uint32_t sc_loc = b_loc * 4u + gh;
                const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
                const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
                const float xsc0 = s_xsc[col0][sc_loc];
                const float xsc1 = s_xsc[col1][sc_loc];
                acc0 = fmaf(float(d0), wsc0 * xsc0, acc0);
                acc1 = fmaf(float(d1), wsc0 * xsc1, acc1);
                acc2 = fmaf(float(d2), wsc8 * xsc0, acc2);
                acc3 = fmaf(float(d3), wsc8 * xsc1, acc3);
                if constexpr (N16) {
                    const float xsc2 = s_xsc[col0 + 8u][sc_loc];
                    const float xsc3 = s_xsc[col1 + 8u][sc_loc];
                    acc4 = fmaf(float(e0), wsc0 * xsc2, acc4);
                    acc5 = fmaf(float(e1), wsc0 * xsc3, acc5);
                    acc6 = fmaf(float(e2), wsc8 * xsc2, acc6);
                    acc7 = fmaf(float(e3), wsc8 * xsc3, acc7);
                }
            }
        }
    } else {
        for (uint32_t b_loc = 0u; b_loc < b_cnt; ++b_loc) {
            const uint32_t b = b_base + b_loc;
            const uint8_t* blk0 = ok0 ? (row0_ptr + size_t(b) * stride) : row0_ptr;
            const uint8_t* blk8 = ok8 ? (row8_ptr + size_t(b) * stride) : row8_ptr;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t g_idx = b * 8u + g;
                if (g_idx >= ng) break;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                uint32_t a0, a1, a2, a3;
                unpack_w32_i8_pair<K_BITS>(blk0, g, c4, a0, a2, lane, f24_reg, s_f600);
                unpack_w32_i8_pair<K_BITS>(blk8, g, c4, a1, a3, lane, f24_reg, s_f600);
                const uint32_t x_off = b_loc * 64u + g * 8u;
                uint32_t b0 = static_cast<uint32_t>(s_x[grp][x_off + c4]);
                uint32_t b1 = static_cast<uint32_t>(s_x[grp][x_off + 4u + c4]);
                mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                if constexpr (N16) {
                    uint32_t b0h = static_cast<uint32_t>(s_x[8u + grp][x_off + c4]);
                    uint32_t b1h = static_cast<uint32_t>(s_x[8u + grp][x_off + 4u + c4]);
                    mma_s8_m16n8k32(e0, e1, e2, e3, a0, a1, a2, a3, b0h, b1h);
                }
                const uint32_t sc_loc = b_loc * 8u + g;
                const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
                const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
                const float xsc0 = s_xsc[col0][sc_loc];
                const float xsc1 = s_xsc[col1][sc_loc];
                acc0 = fmaf(float(d0), wsc0 * xsc0, acc0);
                acc1 = fmaf(float(d1), wsc0 * xsc1, acc1);
                acc2 = fmaf(float(d2), wsc8 * xsc0, acc2);
                acc3 = fmaf(float(d3), wsc8 * xsc1, acc3);
                if constexpr (N16) {
                    const float xsc2 = s_xsc[col0 + 8u][sc_loc];
                    const float xsc3 = s_xsc[col1 + 8u][sc_loc];
                    acc4 = fmaf(float(e0), wsc0 * xsc2, acc4);
                    acc5 = fmaf(float(e1), wsc0 * xsc3, acc5);
                    acc6 = fmaf(float(e2), wsc8 * xsc2, acc6);
                    acc7 = fmaf(float(e3), wsc8 * xsc3, acc7);
                }
            }
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_gate_up_silu_imma(
    const uint8_t* __restrict__ gate_data,
    const __half* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_data,
    const __half* __restrict__ up_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_act,
    HTwistMoeMatmatParams p
) {
    // 256-thread (8-warp = 4 M-warps x 2 K-split warps) INT8 Tensor Core fused Gate+Up+SiLU:
    // Cuts serial K-loop in half with zero memset and zero atomicAdd via in-block smem reduction!
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (16u < count - t_base) ? 16u : (count - t_base);

    const uint32_t tid     = threadIdx.x; // 256 threads = 2 K-halves x 4 M-warps
    const uint32_t sg_id   = tid >> 5;    // 0..7
    const uint32_t k_half  = sg_id >> 2;  // 0 or 1
    const uint32_t m_sg    = sg_id & 3u;  // 0..3 -> 64 rows
    const uint32_t tid_h   = tid & 127u;  // 0..127 within K-half
    const uint32_t lane    = tid & 31u;
    const uint32_t grp     = lane >> 2;   // 0..7
    const uint32_t c4      = lane & 3u;   // 0..3
    const uint32_t col0    = c4 * 2u;
    const uint32_t col1    = col0 + 1u;

    const uint32_t row0 = r_base + m_sg * 16u + grp;
    const uint32_t row8 = row0 + 8u;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);

    __shared__ uint32_t s_pair[16];
    __shared__ uint32_t s_xidx[16];
    __shared__ PolyLutSmem<K_BITS> s_poly;
    const uint32_t f24_reg = 0u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 256u);
    }
    union __align__(16) {
        struct {
            int32_t x[2][16][132];
            float   xsc[2][16][16];
        } st;
        float red[4][32][16];
    } __shared__ smem;

    if (tid < 16u) {
        uint32_t pr = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
        s_pair[tid] = pr;
        s_xidx[tid] = pr / p.top_k;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;

    const uint8_t* g_exp = gate_data + size_t(e) * p.data_stride;
    const __half*  g_sc  = gate_scales + size_t(e) * p.scale_stride;
    const uint8_t* u_exp = up_data + size_t(e) * p.data_stride;
    const __half*  u_sc  = up_scales + size_t(e) * p.scale_stride;

    const uint8_t* g_r0 = ok0 ? (g_exp + size_t(row0) * row_bytes) : g_exp;
    const uint8_t* g_r8 = ok8 ? (g_exp + size_t(row8) * row_bytes) : g_exp;
    const __half*  g_s0 = ok0 ? (g_sc + size_t(row0) * ng) : g_sc;
    const __half*  g_s8 = ok8 ? (g_sc + size_t(row8) * ng) : g_sc;

    const uint8_t* u_r0 = ok0 ? (u_exp + size_t(row0) * row_bytes) : u_exp;
    const uint8_t* u_r8 = ok8 ? (u_exp + size_t(row8) * row_bytes) : u_exp;
    const __half*  u_s0 = ok0 ? (u_sc + size_t(row0) * ng) : u_sc;
    const __half*  u_s8 = ok8 ? (u_sc + size_t(row8) * ng) : u_sc;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    const uint32_t lt_base = tid_h >> 5;  // 0..3 (4 tokens/pass)
    const uint32_t lw4     = tid_h & 31u; // 0..31 (int4 = 4 words -> 128 words)

    if (tile_n <= 8u) {
        for (uint32_t b_outer = 0u; b_outer < nb; b_outer += 4u) {
            const uint32_t b_base = b_outer + k_half * 2u;
            const uint32_t b_cnt = (b_base < nb) ? ((2u < nb - b_base) ? 2u : (nb - b_base)) : 0u;
            if (b_cnt > 0u) {
                const uint32_t n_words4 = b_cnt * 16u;
                const uint32_t ng_chunk = b_cnt * gpb;
                #pragma unroll
                for (uint32_t tp = 0u; tp < 8u; tp += 4u) {
                    uint32_t tl = tp + lt_base;
                    if (tl < tile_n && lw4 < n_words4 && (b_base * 64u + lw4 * 4u) < x4_stride) {
                        *reinterpret_cast<int4*>(&smem.st.x[k_half][tl][lw4 * 4u]) = *reinterpret_cast<const int4*>(x4 + size_t(s_xidx[tl]) * x4_stride + b_base * 64u + lw4 * 4u);
                    } else {
                        *reinterpret_cast<int4*>(&smem.st.x[k_half][tl][lw4 * 4u]) = make_int4(0, 0, 0, 0);
                    }
                }
                {
                    uint32_t t0 = tid_h >> 4, g0 = tid_h & 15u;
                    smem.st.xsc[k_half][t0][g0] = (t0 < tile_n && g0 < ng_chunk && (b_base * gpb + g0) < ng) ? x_scales[size_t(s_xidx[t0]) * ng + b_base * gpb + g0] : 0.0f;
                }
            }
            __syncthreads();
            if (b_cnt > 0u) {
                imma_run_chunk_16<K_BITS, false>(g_r0, g_r8, g_s0, g_s8, ok0, ok8, smem.st.x[k_half], smem.st.xsc[k_half], b_base, b_cnt, stride, gpb, grp, c4, col0, col1, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7, lane, f24_reg, s_poly.ptr(), ng);
                imma_run_chunk_16<K_BITS, false>(u_r0, u_r8, u_s0, u_s8, ok0, ok8, smem.st.x[k_half], smem.st.xsc[k_half], b_base, b_cnt, stride, gpb, grp, c4, col0, col1, au0, au1, au2, au3, au4, au5, au6, au7, lane, f24_reg, s_poly.ptr(), ng);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t b_outer = 0u; b_outer < nb; b_outer += 4u) {
            const uint32_t b_base = b_outer + k_half * 2u;
            const uint32_t b_cnt = (b_base < nb) ? ((2u < nb - b_base) ? 2u : (nb - b_base)) : 0u;
            if (b_cnt > 0u) {
                const uint32_t n_words4 = b_cnt * 16u;
                const uint32_t ng_chunk = b_cnt * gpb;
                #pragma unroll
                for (uint32_t tp = 0u; tp < 16u; tp += 4u) {
                    uint32_t tl = tp + lt_base;
                    if (tl < tile_n && lw4 < n_words4 && (b_base * 64u + lw4 * 4u) < x4_stride) {
                        *reinterpret_cast<int4*>(&smem.st.x[k_half][tl][lw4 * 4u]) = *reinterpret_cast<const int4*>(x4 + size_t(s_xidx[tl]) * x4_stride + b_base * 64u + lw4 * 4u);
                    } else {
                        *reinterpret_cast<int4*>(&smem.st.x[k_half][tl][lw4 * 4u]) = make_int4(0, 0, 0, 0);
                    }
                }
                {
                    uint32_t i0 = tid_h, i1 = tid_h + 128u;
                    uint32_t t0 = i0 >> 4, g0 = i0 & 15u;
                    uint32_t t1 = i1 >> 4, g1 = i1 & 15u;
                    smem.st.xsc[k_half][t0][g0] = (t0 < tile_n && g0 < ng_chunk && (b_base * gpb + g0) < ng) ? x_scales[size_t(s_xidx[t0]) * ng + b_base * gpb + g0] : 0.0f;
                    smem.st.xsc[k_half][t1][g1] = (t1 < tile_n && g1 < ng_chunk && (b_base * gpb + g1) < ng) ? x_scales[size_t(s_xidx[t1]) * ng + b_base * gpb + g1] : 0.0f;
                }
            }
            __syncthreads();
            if (b_cnt > 0u) {
                imma_run_chunk_16<K_BITS, true>(g_r0, g_r8, g_s0, g_s8, ok0, ok8, smem.st.x[k_half], smem.st.xsc[k_half], b_base, b_cnt, stride, gpb, grp, c4, col0, col1, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7, lane, f24_reg, s_poly.ptr(), ng);
                imma_run_chunk_16<K_BITS, true>(u_r0, u_r8, u_s0, u_s8, ok0, ok8, smem.st.x[k_half], smem.st.xsc[k_half], b_base, b_cnt, stride, gpb, grp, c4, col0, col1, au0, au1, au2, au3, au4, au5, au6, au7, lane, f24_reg, s_poly.ptr(), ng);
            }
            __syncthreads();
        }
    }

    if (k_half == 1u) {
        smem.red[m_sg][lane][0]  = ag0; smem.red[m_sg][lane][1]  = ag1;
        smem.red[m_sg][lane][2]  = ag2; smem.red[m_sg][lane][3]  = ag3;
        smem.red[m_sg][lane][4]  = ag4; smem.red[m_sg][lane][5]  = ag5;
        smem.red[m_sg][lane][6]  = ag6; smem.red[m_sg][lane][7]  = ag7;
        smem.red[m_sg][lane][8]  = au0; smem.red[m_sg][lane][9]  = au1;
        smem.red[m_sg][lane][10] = au2; smem.red[m_sg][lane][11] = au3;
        smem.red[m_sg][lane][12] = au4; smem.red[m_sg][lane][13] = au5;
        smem.red[m_sg][lane][14] = au6; smem.red[m_sg][lane][15] = au7;
    }
    __syncthreads();

    if (k_half == 0u) {
        ag0 += smem.red[m_sg][lane][0];  ag1 += smem.red[m_sg][lane][1];
        ag2 += smem.red[m_sg][lane][2];  ag3 += smem.red[m_sg][lane][3];
        ag4 += smem.red[m_sg][lane][4];  ag5 += smem.red[m_sg][lane][5];
        ag6 += smem.red[m_sg][lane][6];  ag7 += smem.red[m_sg][lane][7];
        au0 += smem.red[m_sg][lane][8];  au1 += smem.red[m_sg][lane][9];
        au2 += smem.red[m_sg][lane][10]; au3 += smem.red[m_sg][lane][11];
        au4 += smem.red[m_sg][lane][12]; au5 += smem.red[m_sg][lane][13];
        au6 += smem.red[m_sg][lane][14]; au7 += smem.red[m_sg][lane][15];

        if (ok0) {
            if (col0 < tile_n) out_act[size_t(s_pair[col0]) * p.rows + row0] = (ag0 / (1.0f + expf(-ag0))) * au0;
            if (col1 < tile_n) out_act[size_t(s_pair[col1]) * p.rows + row0] = (ag1 / (1.0f + expf(-ag1))) * au1;
            if (col0 + 8u < tile_n) out_act[size_t(s_pair[col0 + 8u]) * p.rows + row0] = (ag4 / (1.0f + expf(-ag4))) * au4;
            if (col1 + 8u < tile_n) out_act[size_t(s_pair[col1 + 8u]) * p.rows + row0] = (ag5 / (1.0f + expf(-ag5))) * au5;
        }
        if (ok8) {
            if (col0 < tile_n) out_act[size_t(s_pair[col0]) * p.rows + row8] = (ag2 / (1.0f + expf(-ag2))) * au2;
            if (col1 < tile_n) out_act[size_t(s_pair[col1]) * p.rows + row8] = (ag3 / (1.0f + expf(-ag3))) * au3;
            if (col0 + 8u < tile_n) out_act[size_t(s_pair[col0 + 8u]) * p.rows + row8] = (ag6 / (1.0f + expf(-ag6))) * au6;
            if (col1 + 8u < tile_n) out_act[size_t(s_pair[col1 + 8u]) * p.rows + row8] = (ag7 / (1.0f + expf(-ag7))) * au7;
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_matmat_imma(
    const uint8_t* __restrict__ bank_data,
    const __half* __restrict__ bank_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    const float* __restrict__ topk_weights,
    float* __restrict__ out,
    HTwistMoeMatmatParams p
) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (16u < count - t_base) ? 16u : (count - t_base);

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2;
    const uint32_t c4    = lane & 3u;
    const uint32_t col0  = c4 * 2u;
    const uint32_t col1  = col0 + 1u;

    const uint32_t row0 = r_base + sg_id * 16u + grp;
    const uint32_t row8 = row0 + 8u;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);

    __shared__ uint32_t s_pair[16];
    __shared__ uint32_t s_xidx[16];
    __shared__ uint32_t s_tok[16];
    __shared__ float    s_wt[16];
    __shared__ __align__(16) int32_t  s_x[16][132];
    __shared__ float    s_xsc[16][16];
    __shared__ PolyLutSmem<K_BITS> s_poly;
    const uint32_t f24_reg = 0u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 128u);
    }

    if (tid < 16u) {
        uint32_t pr = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
        s_pair[tid] = pr;
        s_tok[tid]  = pr / p.top_k;
        s_xidx[tid] = (p.x_is_pair != 0u) ? pr : s_tok[tid];
        s_wt[tid]   = (topk_weights && tid < tile_n) ? topk_weights[pr] : 1.0f;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;

    const uint8_t* exp_data = bank_data + size_t(e) * p.data_stride;
    const __half*  exp_sc   = bank_scales + size_t(e) * p.scale_stride;
    const uint8_t* r0 = ok0 ? (exp_data + size_t(row0) * row_bytes) : exp_data;
    const uint8_t* r8 = ok8 ? (exp_data + size_t(row8) * row_bytes) : exp_data;
    const __half*  s0 = ok0 ? (exp_sc + size_t(row0) * ng) : exp_sc;
    const __half*  s8 = ok8 ? (exp_sc + size_t(row8) * ng) : exp_sc;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const uint32_t lt_base = tid >> 5;
    const uint32_t lw4     = tid & 31u;

    if (tile_n <= 8u) {
        for (uint32_t b_base = 0u; b_base < nb; b_base += 2u) {
            const uint32_t b_cnt = (2u < nb - b_base) ? 2u : (nb - b_base);
            const uint32_t n_words4 = b_cnt * 16u;
            const uint32_t ng_chunk = b_cnt * gpb;
            #pragma unroll
            for (uint32_t tp = 0u; tp < 8u; tp += 4u) {
                uint32_t tl = tp + lt_base;
                if (tl < tile_n && lw4 < n_words4 && (b_base * 64u + lw4 * 4u) < x4_stride) {
                    *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = *reinterpret_cast<const int4*>(x4 + size_t(s_xidx[tl]) * x4_stride + b_base * 64u + lw4 * 4u);
                } else {
                    *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = make_int4(0, 0, 0, 0);
                }
            }
            {
                uint32_t t0 = tid >> 4, g0 = tid & 15u;
                s_xsc[t0][g0] = (t0 < tile_n && g0 < ng_chunk && (b_base * gpb + g0) < ng) ? x_scales[size_t(s_xidx[t0]) * ng + b_base * gpb + g0] : 0.0f;
            }
            __syncthreads();
            imma_run_chunk_16<K_BITS, false>(r0, r8, s0, s8, ok0, ok8, s_x, s_xsc, b_base, b_cnt, stride, gpb, grp, c4, col0, col1, a0, a1, a2, a3, a4, a5, a6, a7, lane, f24_reg, s_poly.ptr(), ng);
            __syncthreads();
        }
    } else {
        for (uint32_t b_base = 0u; b_base < nb; b_base += 2u) {
            const uint32_t b_cnt = (2u < nb - b_base) ? 2u : (nb - b_base);
            const uint32_t n_words4 = b_cnt * 16u;
            const uint32_t ng_chunk = b_cnt * gpb;
            #pragma unroll
            for (uint32_t tp = 0u; tp < 16u; tp += 4u) {
                uint32_t tl = tp + lt_base;
                if (tl < tile_n && lw4 < n_words4 && (b_base * 64u + lw4 * 4u) < x4_stride) {
                    *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = *reinterpret_cast<const int4*>(x4 + size_t(s_xidx[tl]) * x4_stride + b_base * 64u + lw4 * 4u);
                } else {
                    *reinterpret_cast<int4*>(&s_x[tl][lw4 * 4u]) = make_int4(0, 0, 0, 0);
                }
            }
            {
                uint32_t i0 = tid, i1 = tid + 128u;
                uint32_t t0 = i0 >> 4, g0 = i0 & 15u;
                uint32_t t1 = i1 >> 4, g1 = i1 & 15u;
                s_xsc[t0][g0] = (t0 < tile_n && g0 < ng_chunk && (b_base * gpb + g0) < ng) ? x_scales[size_t(s_xidx[t0]) * ng + b_base * gpb + g0] : 0.0f;
                s_xsc[t1][g1] = (t1 < tile_n && g1 < ng_chunk && (b_base * gpb + g1) < ng) ? x_scales[size_t(s_xidx[t1]) * ng + b_base * gpb + g1] : 0.0f;
            }
            __syncthreads();
            imma_run_chunk_16<K_BITS, true>(r0, r8, s0, s8, ok0, ok8, s_x, s_xsc, b_base, b_cnt, stride, gpb, grp, c4, col0, col1, a0, a1, a2, a3, a4, a5, a6, a7, lane, f24_reg, s_poly.ptr(), ng);
            __syncthreads();
        }
    }

    if (topk_weights) {
        if (ok0) {
            if (col0 < tile_n) atomicAdd(&out[size_t(s_tok[col0]) * p.rows + row0], a0 * s_wt[col0]);
            if (col1 < tile_n) atomicAdd(&out[size_t(s_tok[col1]) * p.rows + row0], a1 * s_wt[col1]);
            if (col0 + 8u < tile_n) atomicAdd(&out[size_t(s_tok[col0 + 8u]) * p.rows + row0], a4 * s_wt[col0 + 8u]);
            if (col1 + 8u < tile_n) atomicAdd(&out[size_t(s_tok[col1 + 8u]) * p.rows + row0], a5 * s_wt[col1 + 8u]);
        }
        if (ok8) {
            if (col0 < tile_n) atomicAdd(&out[size_t(s_tok[col0]) * p.rows + row8], a2 * s_wt[col0]);
            if (col1 < tile_n) atomicAdd(&out[size_t(s_tok[col1]) * p.rows + row8], a3 * s_wt[col1]);
            if (col0 + 8u < tile_n) atomicAdd(&out[size_t(s_tok[col0 + 8u]) * p.rows + row8], a6 * s_wt[col0 + 8u]);
            if (col1 + 8u < tile_n) atomicAdd(&out[size_t(s_tok[col1 + 8u]) * p.rows + row8], a7 * s_wt[col1 + 8u]);
        }
    } else {
        if (ok0) {
            if (col0 < tile_n) out[size_t(s_pair[col0]) * p.rows + row0] = a0;
            if (col1 < tile_n) out[size_t(s_pair[col1]) * p.rows + row0] = a1;
            if (col0 + 8u < tile_n) out[size_t(s_pair[col0 + 8u]) * p.rows + row0] = a4;
            if (col1 + 8u < tile_n) out[size_t(s_pair[col1 + 8u]) * p.rows + row0] = a5;
        }
        if (ok8) {
            if (col0 < tile_n) out[size_t(s_pair[col0]) * p.rows + row8] = a2;
            if (col1 < tile_n) out[size_t(s_pair[col1]) * p.rows + row8] = a3;
            if (col0 + 8u < tile_n) out[size_t(s_pair[col0 + 8u]) * p.rows + row8] = a6;
            if (col1 + 8u < tile_n) out[size_t(s_pair[col1 + 8u]) * p.rows + row8] = a7;
        }
    }
}

// =============================================================================
// 7D. High-Batch INT8 Tensor Core MoE Prefill (64x64 per block = 8 warps = 4x2)
//     Each warp computes 16 rows x 32 tokens (4x m16n8k32), reusing each
//     unpacked weight chunk across 4 N-tiles (4x less weight traffic vs tile_n=16).
// =============================================================================

template <uint32_t K_BITS>
__device__ __forceinline__ void imma_run_blk_32(
    const uint8_t* __restrict__ blk0,
    const uint8_t* __restrict__ blk8,
    const __half*  __restrict__ sc_row0,
    const __half*  __restrict__ sc_row8,
    bool ok0, bool ok8,
    const int32_t (&s_x)[64][68],
    const float   (&s_xsc)[64][8],
    uint32_t b, uint32_t gpb,
    uint32_t n_off, uint32_t grp, uint32_t c4,
    float (&a0)[8], float (&a8)[8],
    uint32_t lane = 0u, uint32_t f24_reg = 0u, const uint32_t* s_f600 = nullptr
) {
    if (gpb == 2u) {
        #pragma unroll
        for (uint32_t gh = 0u; gh < 2u; ++gh) {
            int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t g = gh * 4u + sub;
                uint32_t wa0, wa1, wa2, wa3;
                unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_f600);
                unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_f600);
                const uint32_t x_off = g * 8u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + c4]);
                    uint32_t b1 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + 4u + c4]);
                    mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                }
            }
            const uint32_t g_idx = b * 2u + gh;
            const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
            const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col = n_off + nt * 8u + c4 * 2u;
                const float x0 = s_xsc[col][gh];
                const float x1 = s_xsc[col + 1u][gh];
                a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
            }
        }
    } else if (gpb == 4u) {
        #pragma unroll
        for (uint32_t gh = 0u; gh < 4u; ++gh) {
            int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t g = gh * 2u + sub;
                uint32_t wa0, wa1, wa2, wa3;
                unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_f600);
                unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_f600);
                const uint32_t x_off = g * 8u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + c4]);
                    uint32_t b1 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + 4u + c4]);
                    mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                }
            }
            const uint32_t g_idx = b * 4u + gh;
            const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
            const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col = n_off + nt * 8u + c4 * 2u;
                const float x0 = s_xsc[col][gh];
                const float x1 = s_xsc[col + 1u][gh];
                a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            uint32_t wa0, wa1, wa2, wa3;
            unpack_w32_i8_pair<K_BITS>(blk0, g, c4, wa0, wa2, lane, f24_reg, s_f600);
            unpack_w32_i8_pair<K_BITS>(blk8, g, c4, wa1, wa3, lane, f24_reg, s_f600);
            const uint32_t x_off = g * 8u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + c4]);
                uint32_t b1 = static_cast<uint32_t>(s_x[n_off + nt * 8u + grp][x_off + 4u + c4]);
                mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
            }
            const uint32_t g_idx = b * 8u + g;
            const float wsc0 = ok0 ? __half2float(sc_row0[g_idx]) : 0.0f;
            const float wsc8 = ok8 ? __half2float(sc_row8[g_idx]) : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col = n_off + nt * 8u + c4 * 2u;
                const float x0 = s_xsc[col][g];
                const float x1 = s_xsc[col + 1u][g];
                a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
            }
        }
    }
}

template <uint32_t K_BITS>
__global__ void __launch_bounds__(256, 2) twindragon_htwist_moe_gate_up_silu_imma64(
    const uint8_t* __restrict__ gate_data,
    const __half* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_data,
    const __half* __restrict__ up_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_act,
    HTwistMoeMatmatParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 2-Stage Software-Pipelined cp.async + Ping-Pong Cooperative-sW Fused Gate+Up+SiLU 64x64:
    // - s_W[0]/s_wsc[0] holds Gate[step], s_W[1]/s_wsc[1] holds Up[step] (zero extra smem = 42 KB!).
    // - Prefetches Up[step] weights behind Gate MMA, and Gate[step+1] + cp.async X[step+1] behind Up MMA.
    // - Reads s_X ONCE for both Gate & Up, fuses SiLU(gate)*up in registers, and skips empty N-tiles!
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (64u < count - t_base) ? 64u : (count - t_base);

    const uint32_t tid   = threadIdx.x; // 256 threads (8 warps = 4x2)
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg_m  = sg_id >> 1;  // 0..3 -> 16 rows
    const uint32_t sg_n  = sg_id & 1u;  // 0..1 -> 32 tokens
    const uint32_t grp   = lane >> 2;
    const uint32_t c4    = lane & 3u;

    const uint32_t w_r0  = sg_m * 16u + grp;
    const uint32_t w_r8  = w_r0 + 8u;
    const uint32_t row0  = r_base + w_r0;
    const uint32_t row8  = r_base + w_r8;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);
    const uint32_t n_off = sg_n * 32u;
    const bool warp_active = (n_off < tile_n);
    const uint32_t rem_n   = warp_active ? (tile_n - n_off) : 0u;
    const uint32_t nt_lim  = (rem_n >= 32u) ? 4u : ((rem_n + 7u) >> 3);

    __shared__ uint32_t s_pair[64];
    __shared__ uint32_t s_xidx[64];
    __shared__ __align__(16) uint32_t s_W[2][64][36];   // 18.4 KB (0=Gate, 1=Up)
    __shared__ __align__(16) uint32_t s_X[2][64][36];   // 18.4 KB (double-buffered X)
    __shared__ float                  s_xsc[2][64][4];  //  2.0 KB
    __shared__ __half                 s_wsc[2][64][4];  //  1.0 KB (0=Gate, 1=Up)
    __shared__ PolyLutSmem<K_BITS>    s_poly;           //  256 B F24 / 1 KB F600 / 4 B otherwise
    const uint32_t f24_reg = 0u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 256u);
    }

    if (tid < 64u) {
        uint32_t pr = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
        s_pair[tid] = pr;
        s_xidx[tid] = pr / p.top_k;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;

    const uint8_t* g_exp = gate_data + size_t(e) * p.data_stride;
    const __half*  g_sc  = gate_scales + size_t(e) * p.scale_stride;
    const uint8_t* u_exp = up_data + size_t(e) * p.data_stride;
    const __half*  u_sc  = up_scales + size_t(e) * p.scale_stride;

    float ag0[8] = {0,0,0,0,0,0,0,0}, ag8[8] = {0,0,0,0,0,0,0,0};
    float au0[8] = {0,0,0,0,0,0,0,0}, au8[8] = {0,0,0,0,0,0,0,0};

    const uint32_t lt_base = tid >> 3; // 0..31
    const uint32_t lw4     = tid & 7u; // 0..7
    const uint32_t wr      = tid >> 2; // 0..63
    const uint32_t wc4     = tid & 3u; // 0..3
    const uint32_t sc_lim  = (gpb == 2u) ? 1u : ((gpb == 4u) ? 2u : 4u);

    const uint32_t xidx0   = s_xidx[lt_base];
    const uint32_t xidx1   = s_xidx[lt_base + 32u];
    const uint32_t sc_xidx = s_xidx[wr];
    const bool p_x0        = (lt_base < tile_n);
    const bool p_x1        = (lt_base + 32u < tile_n);
    const bool w_row_ok    = (r_base + wr < p.rows);
    const bool p_wsc       = (w_row_ok && wc4 < sc_lim);
    const bool p_xsc       = (wr < tile_n && wc4 < sc_lim);
    const __half* gsc_row  = w_row_ok ? (g_sc + size_t(r_base + wr) * ng) : g_sc;
    const __half* usc_row  = w_row_ok ? (u_sc + size_t(r_base + wr) * ng) : u_sc;

    auto issue_x_async = [&](uint32_t stage, uint32_t step) {
        const uint32_t col_off = step * 32u + lw4 * 4u;
        const bool ok_x0 = (p_x0 && col_off < x4_stride);
        const bool ok_x1 = (p_x1 && col_off < x4_stride);
        cp_async_cg_16(&s_X[stage][lt_base][lw4 * 4u], ok_x0 ? (x4 + size_t(xidx0) * x4_stride + col_off) : x4, ok_x0);
        cp_async_cg_16(&s_X[stage][lt_base + 32u][lw4 * 4u], ok_x1 ? (x4 + size_t(xidx1) * x4_stride + col_off) : x4, ok_x1);
        cp_async_commit();
    };

    auto run_mma_accum = [&](uint32_t w_slot, uint32_t x_slot, float (&acc0)[8], float (&acc8)[8]) {
        if (!warp_active) return;
        if (gpb == 2u) {
            int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t x_off = sub * 8u;
                uint32_t wa0 = s_W[w_slot][w_r0][x_off + c4];
                uint32_t wa1 = s_W[w_slot][w_r8][x_off + c4];
                uint32_t wa2 = s_W[w_slot][w_r0][x_off + 4u + c4];
                uint32_t wa3 = s_W[w_slot][w_r8][x_off + 4u + c4];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt < nt_lim) {
                        uint32_t b0 = s_X[x_slot][n_off + nt * 8u + grp][x_off + c4];
                        uint32_t b1 = s_X[x_slot][n_off + nt * 8u + grp][x_off + 4u + c4];
                        mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                    }
                }
            }
            const float wsc0 = __half2float(s_wsc[w_slot][w_r0][0]);
            const float wsc8 = __half2float(s_wsc[w_slot][w_r8][0]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                if (nt < nt_lim) {
                    const uint32_t col = n_off + nt * 8u + c4 * 2u;
                    const float x0 = s_xsc[x_slot][col][0];
                    const float x1 = s_xsc[x_slot][col + 1u][0];
                    acc0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, acc0[nt * 2u + 0u]);
                    acc0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, acc0[nt * 2u + 1u]);
                    acc8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, acc8[nt * 2u + 0u]);
                    acc8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, acc8[nt * 2u + 1u]);
                }
            }
        } else if (gpb == 4u) {
            #pragma unroll
            for (uint32_t gh = 0u; gh < 2u; ++gh) {
                int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t x_off = (gh * 2u + s) * 8u;
                    uint32_t wa0 = s_W[w_slot][w_r0][x_off + c4];
                    uint32_t wa1 = s_W[w_slot][w_r8][x_off + c4];
                    uint32_t wa2 = s_W[w_slot][w_r0][x_off + 4u + c4];
                    uint32_t wa3 = s_W[w_slot][w_r8][x_off + 4u + c4];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < nt_lim) {
                            uint32_t b0 = s_X[x_slot][n_off + nt * 8u + grp][x_off + c4];
                            uint32_t b1 = s_X[x_slot][n_off + nt * 8u + grp][x_off + 4u + c4];
                            mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                        }
                    }
                }
                const float wsc0 = __half2float(s_wsc[w_slot][w_r0][gh]);
                const float wsc8 = __half2float(s_wsc[w_slot][w_r8][gh]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt < nt_lim) {
                        const uint32_t col = n_off + nt * 8u + c4 * 2u;
                        const float x0 = s_xsc[x_slot][col][gh];
                        const float x1 = s_xsc[x_slot][col + 1u][gh];
                        acc0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, acc0[nt * 2u + 0u]);
                        acc0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, acc0[nt * 2u + 1u]);
                        acc8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, acc8[nt * 2u + 0u]);
                        acc8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, acc8[nt * 2u + 1u]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                const uint32_t x_off = sub * 8u;
                uint32_t wa0 = s_W[w_slot][w_r0][x_off + c4];
                uint32_t wa1 = s_W[w_slot][w_r8][x_off + c4];
                uint32_t wa2 = s_W[w_slot][w_r0][x_off + 4u + c4];
                uint32_t wa3 = s_W[w_slot][w_r8][x_off + 4u + c4];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt < nt_lim) {
                        uint32_t b0 = s_X[x_slot][n_off + nt * 8u + grp][x_off + c4];
                        uint32_t b1 = s_X[x_slot][n_off + nt * 8u + grp][x_off + 4u + c4];
                        mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                    }
                }
                const float wsc0 = __half2float(s_wsc[w_slot][w_r0][sub]);
                const float wsc8 = __half2float(s_wsc[w_slot][w_r8][sub]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt < nt_lim) {
                        const uint32_t col = n_off + nt * 8u + c4 * 2u;
                        const float x0 = s_xsc[x_slot][col][sub];
                        const float x1 = s_xsc[x_slot][col + 1u][sub];
                        acc0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, acc0[nt * 2u + 0u]);
                        acc0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, acc0[nt * 2u + 1u]);
                        acc8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, acc8[nt * 2u + 0u]);
                        acc8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, acc8[nt * 2u + 1u]);
                    }
                }
            }
        }
    };

    const uint32_t total_steps = nb * 2u;
    RegW128 rw_g, rw_u;
    __half wsc_g = __float2half(0.0f), wsc_u = __float2half(0.0f);
    float xsc_nxt = 0.0f;

    // Prologue: X[0] + Gate[0]
    issue_x_async(0u, 0u);
    prefetch_w128_regs<K_BITS>(g_exp, row_bytes, r_base, p.rows, 0u, stride, 0u, tid, rw_g);
    {
        const uint32_t g0 = (gpb == 2u) ? 0u : wc4;
        wsc_g   = (p_wsc && g0 < ng) ? gsc_row[g0] : __float2half(0.0f);
        xsc_nxt = (p_xsc && g0 < ng) ? x_scales[size_t(sc_xidx) * ng + g0] : 0.0f;
    }
    unpack_w128_regs_to_smem<K_BITS>(rw_g, r_base, p.rows, tid, s_W[0], f24_reg, s_poly.ptr());
    s_wsc[0][wr][wc4] = wsc_g;
    s_xsc[0][wr][wc4] = xsc_nxt;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);
        const uint32_t g_abs_cur = (gpb == 2u) ? step : ((gpb == 4u) ? (step * 2u + wc4) : (step * 4u + wc4));

        // Phase A: Prefetch Up[step] weights while Gate[step] MMA executes!
        prefetch_w128_regs<K_BITS>(u_exp, row_bytes, r_base, p.rows, step >> 1, stride, step & 1u, tid, rw_u);
        wsc_u = (p_wsc && g_abs_cur < ng) ? usc_row[g_abs_cur] : __float2half(0.0f);
        run_mma_accum(0u, cur, ag0, ag8);
        unpack_w128_regs_to_smem<K_BITS>(rw_u, r_base, p.rows, tid, s_W[1], f24_reg, s_poly.ptr());
        s_wsc[1][wr][wc4] = wsc_u;
        __syncthreads();

        // Phase B: Prefetch X[step+1] + Gate[step+1] weights while Up[step] MMA executes!
        if (has_next) {
            const uint32_t ns = step + 1u;
            const uint32_t g_abs_nxt = (gpb == 2u) ? ns : ((gpb == 4u) ? (ns * 2u + wc4) : (ns * 4u + wc4));
            issue_x_async(nxt, ns);
            prefetch_w128_regs<K_BITS>(g_exp, row_bytes, r_base, p.rows, ns >> 1, stride, ns & 1u, tid, rw_g);
            wsc_g   = (p_wsc && g_abs_nxt < ng) ? gsc_row[g_abs_nxt] : __float2half(0.0f);
            xsc_nxt = (p_xsc && g_abs_nxt < ng) ? x_scales[size_t(sc_xidx) * ng + g_abs_nxt] : 0.0f;
        }
        run_mma_accum(1u, cur, au0, au8);
        if (has_next) {
            unpack_w128_regs_to_smem<K_BITS>(rw_g, r_base, p.rows, tid, s_W[0], f24_reg, s_poly.ptr());
            s_wsc[0][wr][wc4] = wsc_g;
            s_xsc[nxt][wr][wc4] = xsc_nxt;
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if (warp_active) {
        if (ok0) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      { float g = ag0[nt * 2u + 0u]; out_act[size_t(s_pair[col]) * p.rows + row0]      = (g / (1.0f + expf(-g))) * au0[nt * 2u + 0u]; }
                if (col + 1u < tile_n) { float g = ag0[nt * 2u + 1u]; out_act[size_t(s_pair[col + 1u]) * p.rows + row0] = (g / (1.0f + expf(-g))) * au0[nt * 2u + 1u]; }
            }
        }
        if (ok8) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      { float g = ag8[nt * 2u + 0u]; out_act[size_t(s_pair[col]) * p.rows + row8]      = (g / (1.0f + expf(-g))) * au8[nt * 2u + 0u]; }
                if (col + 1u < tile_n) { float g = ag8[nt * 2u + 1u]; out_act[size_t(s_pair[col + 1u]) * p.rows + row8] = (g / (1.0f + expf(-g))) * au8[nt * 2u + 1u]; }
            }
        }
    }
#else
    (void)gate_data; (void)gate_scales; (void)up_data; (void)up_scales;
    (void)x4; (void)x_scales; (void)expert_offsets; (void)expert_counts;
    (void)bucket_pairs; (void)tile_expert; (void)tile_tbase; (void)d_num_tiles;
    (void)out_act; (void)p;
#endif
}

template <uint32_t K_BITS>
__global__ void __launch_bounds__(256, 2) twindragon_htwist_moe_matmat_imma64(
    const uint8_t* __restrict__ bank_data,
    const __half* __restrict__ bank_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    const float* __restrict__ topk_weights,
    float* __restrict__ out,
    HTwistMoeMatmatParams p
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 2-Stage Software-Pipelined cp.async + Cooperative-sW INT8 Tensor Core 64x64 MoE Prefill:
    // Prefetches next step's raw weights, w_scales, x_scales, and cp.async s_X BEFORE Tensor Core MMA
    // and skips empty N-tiles (dynamic nt_lim) for sparse experts!
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (64u < count - t_base) ? 64u : (count - t_base);

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg_m  = sg_id >> 1;
    const uint32_t sg_n  = sg_id & 1u;
    const uint32_t grp   = lane >> 2;
    const uint32_t c4    = lane & 3u;

    const uint32_t w_r0  = sg_m * 16u + grp;
    const uint32_t w_r8  = w_r0 + 8u;
    const uint32_t row0  = r_base + w_r0;
    const uint32_t row8  = r_base + w_r8;
    const bool ok0 = (row0 < p.rows);
    const bool ok8 = (row8 < p.rows);
    const uint32_t n_off = sg_n * 32u;
    const bool warp_active = (n_off < tile_n);
    const uint32_t rem_n   = warp_active ? (tile_n - n_off) : 0u;
    const uint32_t nt_lim  = (rem_n >= 32u) ? 4u : ((rem_n + 7u) >> 3);

    __shared__ uint32_t s_pair[64];
    __shared__ uint32_t s_xidx[64];
    __shared__ uint32_t s_tok[64];
    __shared__ float    s_wt[64];
    __shared__ __align__(16) uint32_t s_W[2][64][36];   // 18.4 KB
    __shared__ __align__(16) uint32_t s_X[2][64][36];   // 18.4 KB
    __shared__ float                  s_xsc[2][64][4];  //  2.0 KB
    __shared__ __half                 s_wsc[2][64][4];  //  1.0 KB
    __shared__ PolyLutSmem<K_BITS>    s_poly;           //  256 B F24 / 1 KB F600 / 4 B otherwise
    const uint32_t f24_reg = 0u;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(tid, 256u);
    }

    if (tid < 64u) {
        uint32_t pr = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
        s_pair[tid] = pr;
        s_tok[tid]  = pr / p.top_k;
        s_xidx[tid] = (p.x_is_pair != 0u) ? pr : s_tok[tid];
        s_wt[tid]   = (topk_weights && tid < tile_n) ? topk_weights[pr] : 1.0f;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t gpb = p.groups_per_block;
    const uint32_t x4_stride = td_x4_stride(ng, gpb);
    const size_t row_bytes = size_t(nb) * stride;

    const uint8_t* exp_data = bank_data + size_t(e) * p.data_stride;
    const __half*  exp_sc   = bank_scales + size_t(e) * p.scale_stride;

    float a0[8] = {0,0,0,0,0,0,0,0}, a8[8] = {0,0,0,0,0,0,0,0};

    const uint32_t lt_base = tid >> 3; // 0..31
    const uint32_t lw4     = tid & 7u; // 0..7
    const uint32_t wr      = tid >> 2; // 0..63
    const uint32_t wc4     = tid & 3u; // 0..3
    const uint32_t sc_lim  = (gpb == 2u) ? 1u : ((gpb == 4u) ? 2u : 4u);

    const uint32_t xidx0   = s_xidx[lt_base];
    const uint32_t xidx1   = s_xidx[lt_base + 32u];
    const uint32_t sc_xidx = s_xidx[wr];
    const bool p_x0        = (lt_base < tile_n);
    const bool p_x1        = (lt_base + 32u < tile_n);
    const bool w_row_ok    = (r_base + wr < p.rows);
    const bool p_wsc       = (w_row_ok && wc4 < sc_lim);
    const bool p_xsc       = (wr < tile_n && wc4 < sc_lim);
    const __half* wsc_row  = w_row_ok ? (exp_sc + size_t(r_base + wr) * ng) : exp_sc;

    auto issue_x_async = [&](uint32_t stage, uint32_t step) {
        const uint32_t col_off = step * 32u + lw4 * 4u;
        const bool ok_x0 = (p_x0 && col_off < x4_stride);
        const bool ok_x1 = (p_x1 && col_off < x4_stride);
        cp_async_cg_16(&s_X[stage][lt_base][lw4 * 4u], ok_x0 ? (x4 + size_t(xidx0) * x4_stride + col_off) : x4, ok_x0);
        cp_async_cg_16(&s_X[stage][lt_base + 32u][lw4 * 4u], ok_x1 ? (x4 + size_t(xidx1) * x4_stride + col_off) : x4, ok_x1);
        cp_async_commit();
    };

    const uint32_t total_steps = nb * 2u;
    RegW128 rw_nxt;
    __half  wsc_nxt = __float2half(0.0f);
    float   xsc_nxt = 0.0f;

    issue_x_async(0u, 0u);
    prefetch_w128_regs<K_BITS>(exp_data, row_bytes, r_base, p.rows, 0u, stride, 0u, tid, rw_nxt);
    {
        const uint32_t g0 = (gpb == 2u) ? 0u : wc4;
        wsc_nxt = (p_wsc && g0 < ng) ? wsc_row[g0] : __float2half(0.0f);
        xsc_nxt = (p_xsc && g0 < ng) ? x_scales[size_t(sc_xidx) * ng + g0] : 0.0f;
    }
    unpack_w128_regs_to_smem<K_BITS>(rw_nxt, r_base, p.rows, tid, s_W[0], f24_reg, s_poly.ptr());
    s_wsc[0][wr][wc4] = wsc_nxt;
    s_xsc[0][wr][wc4] = xsc_nxt;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);

        if (has_next) {
            const uint32_t ns = step + 1u;
            const uint32_t g_abs = (gpb == 2u) ? ns : ((gpb == 4u) ? (ns * 2u + wc4) : (ns * 4u + wc4));
            issue_x_async(nxt, ns);
            prefetch_w128_regs<K_BITS>(exp_data, row_bytes, r_base, p.rows, ns >> 1, stride, ns & 1u, tid, rw_nxt);
            wsc_nxt = (p_wsc && g_abs < ng) ? wsc_row[g_abs] : __float2half(0.0f);
            xsc_nxt = (p_xsc && g_abs < ng) ? x_scales[size_t(sc_xidx) * ng + g_abs] : 0.0f;
        }

        if (warp_active) {
            if (gpb == 2u) {
                int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t x_off = sub * 8u;
                    uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                    uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                    uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                    uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < nt_lim) {
                            uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                            uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                            mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                        }
                    }
                }
                const float wsc0 = __half2float(s_wsc[cur][w_r0][0]);
                const float wsc8 = __half2float(s_wsc[cur][w_r8][0]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt < nt_lim) {
                        const uint32_t col = n_off + nt * 8u + c4 * 2u;
                        const float x0 = s_xsc[cur][col][0];
                        const float x1 = s_xsc[cur][col + 1u][0];
                        a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                        a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                        a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                        a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
                    }
                }
            } else if (gpb == 4u) {
                #pragma unroll
                for (uint32_t gh = 0u; gh < 2u; ++gh) {
                    int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    #pragma unroll
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t x_off = (gh * 2u + s) * 8u;
                        uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                        uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                        uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                        uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 4u; ++nt) {
                            if (nt < nt_lim) {
                                uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                                uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                                mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                            }
                        }
                    }
                    const float wsc0 = __half2float(s_wsc[cur][w_r0][gh]);
                    const float wsc8 = __half2float(s_wsc[cur][w_r8][gh]);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < nt_lim) {
                            const uint32_t col = n_off + nt * 8u + c4 * 2u;
                            const float x0 = s_xsc[cur][col][gh];
                            const float x1 = s_xsc[cur][col + 1u][gh];
                            a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                            a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                            a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                            a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    int32_t d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    const uint32_t x_off = sub * 8u;
                    uint32_t wa0 = s_W[cur][w_r0][x_off + c4];
                    uint32_t wa1 = s_W[cur][w_r8][x_off + c4];
                    uint32_t wa2 = s_W[cur][w_r0][x_off + 4u + c4];
                    uint32_t wa3 = s_W[cur][w_r8][x_off + 4u + c4];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < nt_lim) {
                            uint32_t b0 = s_X[cur][n_off + nt * 8u + grp][x_off + c4];
                            uint32_t b1 = s_X[cur][n_off + nt * 8u + grp][x_off + 4u + c4];
                            mma_s8_m16n8k32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                        }
                    }
                    const float wsc0 = __half2float(s_wsc[cur][w_r0][sub]);
                    const float wsc8 = __half2float(s_wsc[cur][w_r8][sub]);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < nt_lim) {
                            const uint32_t col = n_off + nt * 8u + c4 * 2u;
                            const float x0 = s_xsc[cur][col][sub];
                            const float x1 = s_xsc[cur][col + 1u][sub];
                            a0[nt * 2u + 0u] = fmaf(float(d[nt][0]), wsc0 * x0, a0[nt * 2u + 0u]);
                            a0[nt * 2u + 1u] = fmaf(float(d[nt][1]), wsc0 * x1, a0[nt * 2u + 1u]);
                            a8[nt * 2u + 0u] = fmaf(float(d[nt][2]), wsc8 * x0, a8[nt * 2u + 0u]);
                            a8[nt * 2u + 1u] = fmaf(float(d[nt][3]), wsc8 * x1, a8[nt * 2u + 1u]);
                        }
                    }
                }
            }
        }

        if (has_next) {
            unpack_w128_regs_to_smem<K_BITS>(rw_nxt, r_base, p.rows, tid, s_W[nxt], f24_reg, s_poly.ptr());
            s_wsc[nxt][wr][wc4] = wsc_nxt;
            s_xsc[nxt][wr][wc4] = xsc_nxt;
            cp_async_wait_all();
            __syncthreads();
        }
    }

    auto emit = [&](bool ok, uint32_t r, const float (&acc)[8]) {
        if (!ok || !warp_active) return;
        if (topk_weights) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      atomicAdd(&out[size_t(s_tok[col]) * p.rows + r],      acc[nt * 2u + 0u] * s_wt[col]);
                if (col + 1u < tile_n) atomicAdd(&out[size_t(s_tok[col + 1u]) * p.rows + r], acc[nt * 2u + 1u] * s_wt[col + 1u]);
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col = n_off + nt * 8u + c4 * 2u;
                if (col < tile_n)      out[size_t(s_pair[col]) * p.rows + r]      = acc[nt * 2u + 0u];
                if (col + 1u < tile_n) out[size_t(s_pair[col + 1u]) * p.rows + r] = acc[nt * 2u + 1u];
            }
        }
    };
    emit(ok0, row0, a0);
    emit(ok8, row8, a8);
#else
    (void)bank_data; (void)bank_scales; (void)x4; (void)x_scales;
    (void)expert_offsets; (void)expert_counts; (void)bucket_pairs;
    (void)tile_expert; (void)tile_tbase; (void)d_num_tiles;
    (void)topk_weights; (void)out; (void)p;
#endif
}

// High-occupancy 64x16x64 WMMA MoE Prefill (4 warps = 128 threads, 100% active warps,
// 32-byte coalesced sector weight loads, vectorized STS.64/STS.128, compact tile queue).
union MoeMatmat64x16Smem {
    struct {
        __half W[64][72];
        __half X[16][72];
    } ab;
    struct {
        float g[16][64];
        float u[16][64];
    } gu_out;
    float out[16][64];
};

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_gate_up_silu_matmat_64x16(
    const uint8_t* __restrict__ gate_data,
    const __half* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_data,
    const __half* __restrict__ up_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_act,
    HTwistMoeMatmatParams p
) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (16u < count - t_base) ? 16u : (count - t_base);

    const uint32_t tid   = threadIdx.x; // 128 threads (4 warps)
    const uint32_t sg_id = tid >> 5;
    const uint32_t m_off = sg_id * 16u;

    __shared__ uint32_t s_pair[16];
    if (tid < 16u) {
        s_pair[tid] = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t x4_stride = td_x4_stride(ng, p.groups_per_block);
    const uint32_t total_k64 = nb * 4u; // each step = 64 elements = 2 groups of 32

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g, acc_u;
    wmma::fill_fragment(acc_g, 0.0f);
    wmma::fill_fragment(acc_u, 0.0f);

    __shared__ MoeMatmat64x16Smem smem;

    const uint32_t r_grp = tid >> 3; // 0..15 (16 rows per pass, 4 passes = 64 rows)
    const uint32_t c8    = tid & 7u; // 0..7 (c8<4 -> g0, c8>=4 -> g1)
    const uint32_t c4    = c8 & 3u;
    const uint32_t g_sel = c8 >> 2;  // 0 or 1

    const uint8_t* g_exp_data = gate_data + size_t(e) * p.data_stride;
    const __half*  g_exp_sc   = gate_scales + size_t(e) * p.scale_stride;
    const uint8_t* u_exp_data = up_data + size_t(e) * p.data_stride;
    const __half*  u_exp_sc   = up_scales + size_t(e) * p.scale_stride;

    const uint32_t tok_loc = tid >> 3; // 0..15
    const bool tok_ok = (tok_loc < tile_n);
    const uint32_t pair_x = s_pair[tok_loc];
    const uint32_t x_idx  = pair_x / p.top_k;
    const int32_t* x_tok   = tok_ok ? (x4 + size_t(x_idx) * x4_stride) : x4;
    const float*   xsc_tok = tok_ok ? (x_scales + size_t(x_idx) * ng) : x_scales;

    for (uint32_t k64 = 0u; k64 < total_k64; ++k64) {
        const uint32_t b = k64 >> 2;
        const uint32_t g = (k64 & 3u) * 2u + g_sel;
        const uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        const size_t boff = size_t(b) * stride;

        // 1. Load X[16][64] ONCE (128 threads * 8 halfs = 1024 halfs, STS.128)
        __half* x_dst = &smem.ab.X[tok_loc][c8 * 8u];
        if (tok_ok && g_idx < ng) {
            float x_sc = xsc_tok[g_idx];
            int2 pv = *reinterpret_cast<const int2*>(x_tok + k64 * 16u + c8 * 2u);
            __half2 h0 = __floats2half2_rn(float(static_cast<int8_t>(pv.x & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.x >> 8) & 0xFF)) * x_sc);
            __half2 h1 = __floats2half2_rn(float(static_cast<int8_t>((pv.x >> 16) & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.x >> 24) & 0xFF)) * x_sc);
            __half2 h2 = __floats2half2_rn(float(static_cast<int8_t>(pv.y & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.y >> 8) & 0xFF)) * x_sc);
            __half2 h3 = __floats2half2_rn(float(static_cast<int8_t>((pv.y >> 16) & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.y >> 24) & 0xFF)) * x_sc);
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
            );
        } else {
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Load W_gate[64][64] (4 passes of 16 rows, 32B coalesced per row)
        #pragma unroll
        for (uint32_t pr = 0u; pr < 64u; pr += 16u) {
            uint32_t r_loc = pr + r_grp;
            uint32_t row = r_base + r_loc;
            __half* w_lo = &smem.ab.W[r_loc][g_sel * 32u + c4 * 4u];
            __half* w_hi = &smem.ab.W[r_loc][g_sel * 32u + 16u + c4 * 4u];
            if (row < p.rows && g_idx < ng) {
                const uint8_t* rp = g_exp_data + size_t(row) * nb * stride + boff;
                float w_sc = __half2float(g_exp_sc[size_t(row) * ng + g_idx]);
                unpack_w32_chunk<K_BITS>(rp, g, c4, w_sc, w_lo, w_hi);
            } else {
                *reinterpret_cast<uint2*>(w_lo) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(w_hi) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem.ab.W[m_off][kk], 72);
            wmma::load_matrix_sync(b_frag, &smem.ab.X[0u][kk], 72);
            wmma::mma_sync(acc_g, a_frag, b_frag, acc_g);
        }
        __syncthreads();

        // 3. Load W_up[64][64] reusing W smem while X[16][64] stays resident!
        #pragma unroll
        for (uint32_t pr = 0u; pr < 64u; pr += 16u) {
            uint32_t r_loc = pr + r_grp;
            uint32_t row = r_base + r_loc;
            __half* w_lo = &smem.ab.W[r_loc][g_sel * 32u + c4 * 4u];
            __half* w_hi = &smem.ab.W[r_loc][g_sel * 32u + 16u + c4 * 4u];
            if (row < p.rows && g_idx < ng) {
                const uint8_t* rp = u_exp_data + size_t(row) * nb * stride + boff;
                float w_sc = __half2float(u_exp_sc[size_t(row) * ng + g_idx]);
                unpack_w32_chunk<K_BITS>(rp, g, c4, w_sc, w_lo, w_hi);
            } else {
                *reinterpret_cast<uint2*>(w_lo) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(w_hi) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem.ab.W[m_off][kk], 72);
            wmma::load_matrix_sync(b_frag, &smem.ab.X[0u][kk], 72);
            wmma::mma_sync(acc_u, a_frag, b_frag, acc_u);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.gu_out.g[0u][m_off], acc_g, 64, wmma::mem_col_major);
    wmma::store_matrix_sync(&smem.gu_out.u[0u][m_off], acc_u, 64, wmma::mem_col_major);
    __syncthreads();

    const uint32_t t_loc = tid >> 3;        // 0..15
    const uint32_t r_off = (tid & 7u) * 8u; // 0..56
    if (t_loc < tile_n) {
        size_t dst_base = size_t(s_pair[t_loc]) * p.rows + r_base + r_off;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (r_base + r_off + u < p.rows) {
                float gv = smem.gu_out.g[t_loc][r_off + u];
                float uv = smem.gu_out.u[t_loc][r_off + u];
                out_act[dst_base + u] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_matmat_64x16(
    const uint8_t* __restrict__ bank_data,
    const __half* __restrict__ bank_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_tbase,
    const uint32_t* __restrict__ d_num_tiles,
    float* __restrict__ out,
    HTwistMoeMatmatParams p
) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;
    const uint32_t r_base = blockIdx.x * 64u;
    if (r_base >= p.rows) return;

    const uint32_t e      = tile_expert[tile_id];
    const uint32_t t_base = tile_tbase[tile_id];
    const uint32_t count  = expert_counts[e];
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (16u < count - t_base) ? 16u : (count - t_base);

    const uint32_t tid   = threadIdx.x; // 128 threads (4 warps)
    const uint32_t sg_id = tid >> 5;
    const uint32_t m_off = sg_id * 16u;

    __shared__ uint32_t s_pair[16];
    if (tid < 16u) {
        s_pair[tid] = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t x4_stride = td_x4_stride(ng, p.groups_per_block);
    const uint32_t total_k64 = nb * 4u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    __shared__ MoeMatmat64x16Smem smem;

    const uint32_t r_grp = tid >> 3; // 0..15
    const uint32_t c8    = tid & 7u; // 0..7
    const uint32_t c4    = c8 & 3u;
    const uint32_t g_sel = c8 >> 2;

    const uint8_t* exp_data = bank_data + size_t(e) * p.data_stride;
    const __half*  exp_sc   = bank_scales + size_t(e) * p.scale_stride;

    const uint32_t tok_loc = tid >> 3;
    const bool tok_ok = (tok_loc < tile_n);
    const uint32_t pair_x = s_pair[tok_loc];
    const uint32_t x_idx  = (p.x_is_pair != 0u) ? pair_x : (pair_x / p.top_k);
    const int32_t* x_tok   = tok_ok ? (x4 + size_t(x_idx) * x4_stride) : x4;
    const float*   xsc_tok = tok_ok ? (x_scales + size_t(x_idx) * ng) : x_scales;

    for (uint32_t k64 = 0u; k64 < total_k64; ++k64) {
        const uint32_t b = k64 >> 2;
        const uint32_t g = (k64 & 3u) * 2u + g_sel;
        const uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);
        const size_t boff = size_t(b) * stride;

        __half* x_dst = &smem.ab.X[tok_loc][c8 * 8u];
        if (tok_ok && g_idx < ng) {
            float x_sc = xsc_tok[g_idx];
            int2 pv = *reinterpret_cast<const int2*>(x_tok + k64 * 16u + c8 * 2u);
            __half2 h0 = __floats2half2_rn(float(static_cast<int8_t>(pv.x & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.x >> 8) & 0xFF)) * x_sc);
            __half2 h1 = __floats2half2_rn(float(static_cast<int8_t>((pv.x >> 16) & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.x >> 24) & 0xFF)) * x_sc);
            __half2 h2 = __floats2half2_rn(float(static_cast<int8_t>(pv.y & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.y >> 8) & 0xFF)) * x_sc);
            __half2 h3 = __floats2half2_rn(float(static_cast<int8_t>((pv.y >> 16) & 0xFF)) * x_sc, float(static_cast<int8_t>((pv.y >> 24) & 0xFF)) * x_sc);
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
            );
        } else {
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (uint32_t pr = 0u; pr < 64u; pr += 16u) {
            uint32_t r_loc = pr + r_grp;
            uint32_t row = r_base + r_loc;
            __half* w_lo = &smem.ab.W[r_loc][g_sel * 32u + c4 * 4u];
            __half* w_hi = &smem.ab.W[r_loc][g_sel * 32u + 16u + c4 * 4u];
            if (row < p.rows && g_idx < ng) {
                const uint8_t* rp = exp_data + size_t(row) * nb * stride + boff;
                float w_sc = __half2float(exp_sc[size_t(row) * ng + g_idx]);
                unpack_w32_chunk<K_BITS>(rp, g, c4, w_sc, w_lo, w_hi);
            } else {
                *reinterpret_cast<uint2*>(w_lo) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(w_hi) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem.ab.W[m_off][kk], 72);
            wmma::load_matrix_sync(b_frag, &smem.ab.X[0u][kk], 72);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.out[0u][m_off], acc, 64, wmma::mem_col_major);
    __syncthreads();

    const uint32_t t_loc = tid >> 3;
    const uint32_t r_off = (tid & 7u) * 8u;
    if (t_loc < tile_n) {
        size_t dst_base = size_t(s_pair[t_loc]) * p.rows + r_base + r_off;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (r_base + r_off + u < p.rows) {
                out[dst_base + u] = smem.out[t_loc][r_off + u];
            }
        }
    }
}

union MoeMatmatSmem {
    struct {
        __half W[64][40];
        __half X[32][40];
    } ab;
    float out[32][64];
};

template <uint32_t K_BITS>
__global__ void twindragon_htwist_moe_grouped_matmat(
    const uint8_t* __restrict__ bank_data,
    const __half* __restrict__ bank_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_counts,
    const uint32_t* __restrict__ bucket_pairs,
    float* __restrict__ out,
    HTwistMoeMatmatParams p
) {
    const uint32_t e      = blockIdx.z;
    const uint32_t count  = expert_counts[e];
    const uint32_t t_base = blockIdx.y * 32u;
    const uint32_t r_base = blockIdx.x * 64u;
    if (t_base >= count || r_base >= p.rows) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg_id = tid >> 5;
    const uint32_t start  = expert_offsets[e];
    const uint32_t tile_n = (32u < count - t_base) ? 32u : (count - t_base);

    __shared__ uint32_t s_pair[32];
    if (tid < 32u) {
        s_pair[tid] = (tid < tile_n) ? bucket_pairs[start + t_base + tid] : 0u;
    }
    __syncthreads();

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint32_t x4_stride = td_x4_stride(ng, p.groups_per_block);
    const uint32_t total_g32 = nb * 8u;

    const uint32_t sg_m = sg_id >> 1; // 0..3 -> 16 rows
    const uint32_t sg_n = sg_id & 1u; // 0..1 -> 16 tokens
    const uint32_t m_off = sg_m * 16u;
    const uint32_t n_off = sg_n * 16u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    __shared__ MoeMatmatSmem smem;

    const uint32_t idx64  = tid >> 2;
    const uint32_t c4     = tid & 3u;
    const uint32_t row    = r_base + idx64;
    const bool row_ok = (row < p.rows);

    const uint8_t* exp_data = bank_data + size_t(e) * p.data_stride;
    const __half*  exp_sc   = bank_scales + size_t(e) * p.scale_stride;
    const uint8_t* row_ptr  = row_ok ? (exp_data + size_t(row) * nb * stride) : exp_data;
    const __half*  sc_row   = row_ok ? (exp_sc + size_t(row) * ng) : exp_sc;

    const uint32_t tok_loc = tid >> 3; // 0..31
    const uint32_t c8      = tid & 7u; // 0..7
    const bool tok_ok  = (tok_loc < tile_n);
    const uint32_t pair_x = s_pair[tok_loc];
    const uint32_t x_idx  = (p.x_is_pair != 0u) ? pair_x : (pair_x / p.top_k);
    const int32_t* x_tok   = tok_ok ? (x4 + size_t(x_idx) * x4_stride) : x4;
    const float*   xsc_tok = tok_ok ? (x_scales + size_t(x_idx) * ng) : x_scales;

    for (uint32_t kg = 0u; kg < total_g32; ++kg) {
        const uint32_t b = kg >> 3;
        const uint32_t g = kg & 7u;
        const uint32_t g_idx = td_group_idx_from_sub32(b, g, p.groups_per_block);

        __half* w_lo_dst = &smem.ab.W[idx64][c4 * 4u];
        __half* w_hi_dst = &smem.ab.W[idx64][16u + c4 * 4u];
        if (row_ok && g_idx < ng) {
            unpack_w32_chunk<K_BITS>(row_ptr + size_t(b) * stride, g, c4, __half2float(sc_row[g_idx]), w_lo_dst, w_hi_dst);
        } else {
            const __half z = __float2half(0.0f);
            w_lo_dst[0] = z; w_lo_dst[1] = z; w_lo_dst[2] = z; w_lo_dst[3] = z;
            w_hi_dst[0] = z; w_hi_dst[1] = z; w_hi_dst[2] = z; w_hi_dst[3] = z;
        }

        __half* x_dst = &smem.ab.X[tok_loc][c8 * 4u];
        if (tok_ok && g_idx < ng) {
            float x_sc = xsc_tok[g_idx];
            int32_t xp = x_tok[kg * 8u + c8];
            x_dst[0] = __float2half(float(static_cast<int8_t>(xp & 0xFF)) * x_sc);
            x_dst[1] = __float2half(float(static_cast<int8_t>((xp >> 8) & 0xFF)) * x_sc);
            x_dst[2] = __float2half(float(static_cast<int8_t>((xp >> 16) & 0xFF)) * x_sc);
            x_dst[3] = __float2half(float(static_cast<int8_t>((xp >> 24) & 0xFF)) * x_sc);
        } else {
            const __half z = __float2half(0.0f);
            x_dst[0] = z; x_dst[1] = z; x_dst[2] = z; x_dst[3] = z;
        }

        __syncthreads();

        if (n_off < tile_n) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &smem.ab.W[m_off][kk], 40);
                wmma::load_matrix_sync(b_frag, &smem.ab.X[n_off][kk], 40);
                wmma::mma_sync(acc, a_frag, b_frag, acc);
            }
        }

        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.out[n_off][m_off], acc, 64, wmma::mem_col_major);
    __syncthreads();

    const uint32_t t_loc = tid >> 3;
    const uint32_t r_grp = (tid & 7u) * 8u;
    if (t_loc < tile_n) {
        size_t dst_base = size_t(s_pair[t_loc]) * p.rows + r_base + r_grp;
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (r_base + r_grp + u < p.rows) {
                out[dst_base + u] = smem.out[t_loc][r_grp + u];
            }
        }
    }
}

__global__ void twindragon_moe_scatter_reduce(
    const float* __restrict__ moe_down,
    const float* __restrict__ topk_weights,
    float* __restrict__ h_out,
    MoeScatterReduceParams p
) {
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    if (col >= p.dim) return;
    const uint32_t tok = blockIdx.y;

    float sum = 0.0f;
    for (uint32_t k = 0u; k < p.top_k; ++k) {
        uint32_t pair = tok * p.top_k + k;
        float w = topk_weights[pair];
        if (w != 0.0f) {
            sum = fmaf(w, moe_down[size_t(pair) * p.dim + col], sum);
        }
    }
    h_out[size_t(tok) * p.dim + col] += sum;
}

// =============================================================================
// Host Context & Dispatch Driver
// =============================================================================

struct CudaLinear {
    uint8_t* data = nullptr;
    __half*  w_scales = nullptr;
    int8_t*  rht_signs = nullptr;
    uint32_t rows = 0, cols = 0;
    uint32_t num_blocks = 0, block_stride = 0;
    uint32_t num_groups = 0, groups_per_block = 0;
    uint32_t k_bits = 4, has_rht = 0;
    uint64_t signs_hash = 0;
};

struct CudaExpertBank {
    uint8_t* data = nullptr;
    __half*  w_scales = nullptr;
    int8_t*  rht_signs = nullptr;
    uint32_t rows = 0, cols = 0;
    uint32_t num_blocks = 0, block_stride = 0;
    uint32_t num_groups = 0, groups_per_block = 0;
    uint32_t k_bits = 4, has_rht = 0;
    uint32_t data_stride = 0, scale_stride = 0;
    uint64_t signs_hash = 0;
};

struct CudaMoeLayer {
    float* router_gate = nullptr;
    __half* router_gate_f16 = nullptr;
    uint32_t num_experts = 0, top_k = 0, moe_inter = 0, norm_topk_prob = 0;
    CudaExpertBank exp_gate{}, exp_up{}, exp_down{};
    bool has_shared_expert = false;
    CudaLinear shared_gate{}, shared_up{}, shared_down{};
    bool has_shared_gate = false;
    float* shared_expert_gate = nullptr;
};

struct CudaLayer {
    float* input_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    uint32_t q_norm_len = 0, k_norm_len = 0;
    bool has_q_norm = false, has_k_norm = false;
    CudaLinear q_proj{}, k_proj{}, v_proj{}, o_proj{};
    float* q_bias = nullptr;
    float* k_bias = nullptr;
    float* v_bias = nullptr;
    bool is_moe = false;
    CudaLinear gate_proj{}, up_proj{}, down_proj{};
    CudaMoeLayer moe{};
    __half* k_cache = nullptr;  // F16 (__half), RHT-I8 (int8_t), or RHT-Q4 (uint16_t)
    __half* v_cache = nullptr;
    __half* k_scales = nullptr; // [kv_cap * n_kv_heads * 2] when kv_mode != 0
    __half* v_scales = nullptr;
};

struct TwindragonCudaCtx {
    cudaStream_t stream = nullptr;
    cudaStream_t stream_aux1 = nullptr;
    cudaStream_t stream_aux2 = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_end = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join1 = nullptr;
    cudaEvent_t ev_join2 = nullptr;
    cublasHandle_t cublas = nullptr;
    __half* d_w_f16 = nullptr;
    size_t  d_w_f16_cap = 0;
    __half* d_x_f16 = nullptr;
    size_t  d_x_f16_cap = 0;

    uint32_t d = 0, inter = 0, n_layers = 0, n_q_heads = 0, n_kv_heads = 0;
    uint32_t head_dim = 0, vocab_size = 0, max_seq = 0, kv_cap = 0, batch_max = 0, kv_mode = 0;
    float eps = 1e-6f;
    float act_qmax = 127.0f;
    float moe_top_p = 1.0f;
    uint32_t moe_min_k = 0u;
    uint32_t moe_top_k_override = 0u;
    uint32_t moe_spec_budget = 0u;
    uint32_t moe_matmat_min_batch = 4u;
    bool host_uploads_dirty = true;
    uint32_t shared_prefix_len = 0u;
    uint32_t det_mode = 0u;

    void* dummy_buf = nullptr;
    float* final_norm = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    uint16_t* embed_bf16 = nullptr;
    CudaLinear lm_head{};
    std::vector<CudaLayer> layers;

    // Pinned host + device args for zero-launch-overhead CUDA Graph decode
    uint32_t* d_step_args = nullptr; // [0] = token_id, [1] = pos
    uint32_t* h_step_args = nullptr; // pinned host [2]
    uint32_t* h_argmax = nullptr;    // pinned host [1]
    std::unordered_map<uint64_t, cudaGraphExec_t> decode_graphs;

    // Lazy multi-sequence batched decode scratch + CUDA Graphs
    uint32_t  batch_decode_cap = 0;
    uint32_t* d_batch_args = nullptr;   // device [3 * cap]: toks | pos | slots
    uint32_t* h_batch_args = nullptr;   // pinned host [3 * cap]
    uint32_t* h_batch_argmax = nullptr; // pinned host [cap]
    uint32_t* b_batch_argmax = nullptr; // device [cap]
    float*    b_logits_batch = nullptr; // device [cap * vocab_size]
    std::unordered_map<uint64_t, cudaGraphExec_t> batch_decode_graphs;

    // Device scratch
    uint32_t* d_tok_ids = nullptr;
    float* b_h = nullptr;
    float* b_xnorm = nullptr;
    int8_t* b_xq8 = nullptr;
    float* b_xsc = nullptr;
    float* b_q = nullptr;
    float* b_k = nullptr;
    float* b_v = nullptr;
    float* b_attn = nullptr;
    float* b_gate = nullptr;
    float* b_up = nullptr;
    float* b_logits = nullptr;
    size_t verify_logits_cap = 0;
    float* b_verify_logits = nullptr;
    float* b_argmax_val = nullptr;
    uint32_t* b_argmax_idx = nullptr;
    uint32_t* b_argmax = nullptr;
    size_t gen_tokens_cap = 0;
    uint32_t* b_gen_tokens = nullptr;
    float* b_gqa_part_m = nullptr;
    float* b_gqa_part_l = nullptr;
    float4* b_gqa_part_o = nullptr;
    float* b_batch_gqa_part_m = nullptr;
    float* b_batch_gqa_part_l = nullptr;
    float4* b_batch_gqa_part_o = nullptr;

    // MoE scratch
    size_t moe_pairs_cap = 0;
    size_t moe_elems_cap = 0;
    uint32_t* b_topk_ids = nullptr;
    float* b_topk_weights = nullptr;
    float* b_router_logits = nullptr;
    float* b_moe_gate = nullptr;
    float* b_moe_up = nullptr;
    int8_t* b_moe_xq8 = nullptr;
    float* b_moe_xsc = nullptr;
    float* b_shared_out = nullptr;
    uint32_t* b_expert_offsets = nullptr;
    uint32_t* b_expert_counts = nullptr;
    uint32_t* b_bucket_pairs = nullptr;
    uint32_t* b_tile_expert = nullptr;
    uint32_t* b_tile_tbase = nullptr;
    uint32_t* d_num_tiles = nullptr;
    uint32_t* d_router_counter = nullptr;
    float* b_moe_down = nullptr;

};

template <typename T>
static T* cuda_alloc_copy(const void* src, size_t bytes) {
    if (bytes == 0) bytes = 16;
    void* p = nullptr;
    TWINDRAGON_CUDA_CHECK(cudaMalloc(&p, bytes));
    if (src && p) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
    }
    return static_cast<T*>(p);
}

static void free_linear(CudaLinear& m) {
    if (m.data) cudaFree(m.data);
    if (m.w_scales) cudaFree(m.w_scales);
    if (m.rht_signs) cudaFree(m.rht_signs);
    m = CudaLinear{};
}

static void free_bank(CudaExpertBank& b) {
    if (b.data) cudaFree(b.data);
    if (b.w_scales) cudaFree(b.w_scales);
    if (b.rht_signs) cudaFree(b.rht_signs);
    b = CudaExpertBank{};
}

static uint64_t hash_signs(const int8_t* signs, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (signs) {
        for (size_t i = 0; i < len; ++i) {
            h ^= uint64_t(uint8_t(signs[i]));
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static inline bool same_quant_input(const CudaLinear& a, const CudaLinear& b) {
    return a.cols == b.cols && a.groups_per_block == b.groups_per_block
        && a.has_rht == b.has_rht && a.signs_hash == b.signs_hash;
}

static inline bool same_quant_bank_linear(const CudaExpertBank& a, const CudaLinear& b) {
    return a.cols == b.cols && a.groups_per_block == b.groups_per_block
        && a.has_rht == b.has_rht && a.signs_hash == b.signs_hash;
}

static void ensure_moe_scratch(TwindragonCudaCtx* ctx, uint32_t top_k, uint32_t moe_inter, bool need_shared_out) {
    size_t pairs = size_t(ctx->batch_max) * size_t(top_k);
    size_t elems = pairs * size_t(moe_inter);
    if (pairs > ctx->moe_pairs_cap) {
        if (ctx->b_topk_ids) cudaFree(ctx->b_topk_ids);
        if (ctx->b_topk_weights) cudaFree(ctx->b_topk_weights);
        if (ctx->b_router_logits) cudaFree(ctx->b_router_logits);
        if (ctx->b_bucket_pairs) cudaFree(ctx->b_bucket_pairs);
        if (ctx->b_tile_expert) cudaFree(ctx->b_tile_expert);
        if (ctx->b_tile_tbase) cudaFree(ctx->b_tile_tbase);
        if (ctx->b_moe_down) cudaFree(ctx->b_moe_down);
        ctx->moe_pairs_cap = pairs;
        ctx->b_topk_ids      = cuda_alloc_copy<uint32_t>(nullptr, pairs * sizeof(uint32_t));
        ctx->b_topk_weights  = cuda_alloc_copy<float>(nullptr, pairs * sizeof(float));
        ctx->b_router_logits = cuda_alloc_copy<float>(nullptr, size_t(ctx->batch_max) * 256u * sizeof(float));
        ctx->b_bucket_pairs  = cuda_alloc_copy<uint32_t>(nullptr, pairs * sizeof(uint32_t));
        ctx->b_tile_expert   = cuda_alloc_copy<uint32_t>(nullptr, pairs * sizeof(uint32_t));
        ctx->b_tile_tbase    = cuda_alloc_copy<uint32_t>(nullptr, pairs * sizeof(uint32_t));
        ctx->b_moe_down      = cuda_alloc_copy<float>(nullptr, pairs * size_t(ctx->d) * sizeof(float));
    }
    if (!ctx->b_expert_offsets) {
        ctx->b_expert_offsets = cuda_alloc_copy<uint32_t>(nullptr, 256u * sizeof(uint32_t));
        ctx->b_expert_counts  = cuda_alloc_copy<uint32_t>(nullptr, 256u * sizeof(uint32_t));
        ctx->d_num_tiles      = cuda_alloc_copy<uint32_t>(nullptr, sizeof(uint32_t));
        ctx->d_router_counter = cuda_alloc_copy<uint32_t>(nullptr, sizeof(uint32_t));
        TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->d_router_counter, 0, sizeof(uint32_t)));
    }
    if (elems > ctx->moe_elems_cap) {
        if (ctx->b_moe_gate) cudaFree(ctx->b_moe_gate);
        if (ctx->b_moe_up) cudaFree(ctx->b_moe_up);
        if (ctx->b_moe_xq8) cudaFree(ctx->b_moe_xq8);
        if (ctx->b_moe_xsc) cudaFree(ctx->b_moe_xsc);
        ctx->moe_elems_cap = elems;
        ctx->b_moe_gate = cuda_alloc_copy<float>(nullptr, elems * sizeof(float));
        ctx->b_moe_up   = cuda_alloc_copy<float>(nullptr, elems * sizeof(float));
        ctx->b_moe_xq8  = cuda_alloc_copy<int8_t>(nullptr, elems * sizeof(int8_t));
        ctx->b_moe_xsc  = cuda_alloc_copy<float>(nullptr, (elems / 32u) * sizeof(float));
    }
    if (need_shared_out && !ctx->b_shared_out) {
        ctx->b_shared_out = cuda_alloc_copy<float>(nullptr, size_t(ctx->batch_max) * ctx->d * sizeof(float));
    }
}

static void invalidate_decode_graphs(TwindragonCudaCtx* ctx) {
    if (!ctx) return;
    if (ctx->decode_graphs.empty() && ctx->batch_decode_graphs.empty()) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    for (auto& kv : ctx->decode_graphs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    ctx->decode_graphs.clear();
    for (auto& kv : ctx->batch_decode_graphs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    ctx->batch_decode_graphs.clear();
}

static void ensure_batch_decode_scratch(TwindragonCudaCtx* ctx, uint32_t batch) {
    if (batch <= ctx->batch_decode_cap) return;
    invalidate_decode_graphs(ctx);
    uint32_t new_cap = (batch < 32u) ? 32u : batch;
    if (ctx->d_batch_args) cudaFree(ctx->d_batch_args);
    if (ctx->h_batch_args) cudaFreeHost(ctx->h_batch_args);
    if (ctx->h_batch_argmax) cudaFreeHost(ctx->h_batch_argmax);
    if (ctx->b_batch_argmax) cudaFree(ctx->b_batch_argmax);
    if (ctx->b_logits_batch) cudaFree(ctx->b_logits_batch);
    if (ctx->b_batch_gqa_part_m) cudaFree(ctx->b_batch_gqa_part_m);
    if (ctx->b_batch_gqa_part_l) cudaFree(ctx->b_batch_gqa_part_l);
    if (ctx->b_batch_gqa_part_o) cudaFree(ctx->b_batch_gqa_part_o);
    ctx->batch_decode_cap = new_cap;
    ctx->d_batch_args   = cuda_alloc_copy<uint32_t>(nullptr, size_t(new_cap) * 3u * sizeof(uint32_t));
    TWINDRAGON_CUDA_CHECK(cudaMallocHost(&ctx->h_batch_args, size_t(new_cap) * 3u * sizeof(uint32_t)));
    TWINDRAGON_CUDA_CHECK(cudaMallocHost(&ctx->h_batch_argmax, size_t(new_cap) * sizeof(uint32_t)));
    ctx->b_batch_argmax = cuda_alloc_copy<uint32_t>(nullptr, size_t(new_cap) * sizeof(uint32_t));
    ctx->b_logits_batch = cuda_alloc_copy<float>(nullptr, size_t(new_cap) * size_t(ctx->vocab_size) * sizeof(float));
    const size_t bgqa_slots = size_t(new_cap) * size_t(ctx->n_q_heads) * 32u;
    ctx->b_batch_gqa_part_m = cuda_alloc_copy<float>(nullptr, bgqa_slots * sizeof(float));
    ctx->b_batch_gqa_part_l = cuda_alloc_copy<float>(nullptr, bgqa_slots * sizeof(float));
    ctx->b_batch_gqa_part_o = cuda_alloc_copy<float4>(nullptr, bgqa_slots * 32u * sizeof(float4));
}

static uint32_t calc_batch_gqa_splits(const TwindragonCudaCtx* ctx, uint32_t batch, uint32_t max_pos) {
    if (ctx->head_dim != 128u || ctx->kv_mode != 0u) return 1u;
    uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
    if (gqa_group < 2u || gqa_group > 16u) return 1u;
    uint32_t base_ctas = ctx->n_kv_heads * batch;
    if (max_pos < 64u || base_ctas >= 512u) return 1u;
    uint32_t ns = (512u + base_ctas - 1u) / base_ctas;
    uint32_t max_by_len = (max_pos + 1u) / 32u;
    if (max_by_len < 1u) max_by_len = 1u;
    if (ns > max_by_len) ns = max_by_len;
    if (ns > 16u) ns = 16u;
    return ns;
}

static uint32_t calc_cascade_prefix_splits(const TwindragonCudaCtx* ctx, uint32_t batch, uint32_t prefix_len) {
    if (prefix_len < 64u) return 1u;
    uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
    uint32_t m_tiles = (batch * gqa_group + 63u) / 64u;
    uint32_t base_ctas = ctx->n_kv_heads * m_tiles;
    uint32_t ns = (512u + base_ctas - 1u) / base_ctas;
    uint32_t max_by_len = prefix_len / 128u;
    if (max_by_len < 1u) max_by_len = 1u;
    if (ns > max_by_len) ns = max_by_len;
    if (ns > 32u) ns = 32u;
    if (ns < 1u) ns = 1u;
    return ns;
}

static size_t kv_token_bytes(const TwindragonCudaCtx* ctx) {
    const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
    if (ctx->kv_mode == 2u) return kv_dim / 2u;              // packed 4-bit (64 B per head)
    if (ctx->kv_mode == 1u) return kv_dim;                   // int8 (128 B per head)
    return kv_dim * sizeof(__half);                          // FP16 (256 B per head)
}

static size_t kv_scale_token_bytes(const TwindragonCudaCtx* ctx) {
    if (ctx->kv_mode == 0u) return 0u;
    return size_t(ctx->n_kv_heads) * 2u * sizeof(__half);    // 2 half scales per head-token
}

static void ensure_kv_capacity_raw(TwindragonCudaCtx* ctx, uint32_t needed, bool clamp_max_seq = false) {
    if (ctx->host_uploads_dirty) {
        // Ensure all default-stream H2D weight/norm/router_f16 uploads finish before any non-blocking ctx->stream kernel reads them.
        TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(0));
        ctx->host_uploads_dirty = false;
    }
    if (clamp_max_seq && needed > ctx->max_seq) needed = ctx->max_seq;
    if (needed <= ctx->kv_cap) return;
    invalidate_decode_graphs(ctx);
    uint32_t new_cap = ctx->kv_cap;
    while (new_cap < needed) {
        uint32_t doubled = new_cap * 2u;
        new_cap = (doubled < new_cap) ? needed : doubled;
    }
    if (clamp_max_seq && new_cap > ctx->max_seq) new_cap = ctx->max_seq;
    const size_t tok_b = kv_token_bytes(ctx);
    const size_t old_bytes = size_t(ctx->kv_cap) * tok_b;
    const size_t new_bytes = size_t(new_cap) * tok_b;
    const size_t sc_tok_b = kv_scale_token_bytes(ctx);
    const size_t old_sc_bytes = size_t(ctx->kv_cap) * sc_tok_b;
    const size_t new_sc_bytes = size_t(new_cap) * sc_tok_b;

    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        __half* nk = cuda_alloc_copy<__half>(nullptr, new_bytes);
        __half* nv = cuda_alloc_copy<__half>(nullptr, new_bytes);
        TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nk) + old_bytes, 0, new_bytes - old_bytes, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nv) + old_bytes, 0, new_bytes - old_bytes, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(nk, ctx->layers[l].k_cache, old_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(nv, ctx->layers[l].v_cache, old_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
        __half* nks = nullptr;
        __half* nvs = nullptr;
        if (sc_tok_b > 0u) {
            nks = cuda_alloc_copy<__half>(nullptr, new_sc_bytes);
            nvs = cuda_alloc_copy<__half>(nullptr, new_sc_bytes);
            TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nks) + old_sc_bytes, 0, new_sc_bytes - old_sc_bytes, ctx->stream));
            TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nvs) + old_sc_bytes, 0, new_sc_bytes - old_sc_bytes, ctx->stream));
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(nks, ctx->layers[l].k_scales, old_sc_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(nvs, ctx->layers[l].v_scales, old_sc_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
        }
        TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        cudaFree(ctx->layers[l].k_cache);
        cudaFree(ctx->layers[l].v_cache);
        ctx->layers[l].k_cache = nk;
        ctx->layers[l].v_cache = nv;
        if (sc_tok_b > 0u) {
            if (ctx->layers[l].k_scales) cudaFree(ctx->layers[l].k_scales);
            if (ctx->layers[l].v_scales) cudaFree(ctx->layers[l].v_scales);
            ctx->layers[l].k_scales = nks;
            ctx->layers[l].v_scales = nvs;
        }
    }
    ctx->kv_cap = new_cap;
}

static void ensure_kv_capacity(TwindragonCudaCtx* ctx, uint32_t needed) {
    ensure_kv_capacity_raw(ctx, needed, true);
}

static void launch_quant_x(TwindragonCudaCtx* ctx, const CudaLinear& m, const float* x_f32, uint32_t batch) {
    RhtQuantParams qp { m.cols, td_group_elems_from_gpb(m.groups_per_block), m.num_groups, m.has_rht, ctx->act_qmax };
    twindragon_rht64_quant_x<<<dim3((m.cols + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
        x_f32, m.has_rht ? m.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
        ctx->b_xq8, ctx->b_xsc, qp
    );
}

static void launch_rmsnorm_quant_raw(
    TwindragonCudaCtx* ctx,
    const float* x_buf,
    const float* norm_w,
    uint32_t groups_per_block,
    uint32_t num_groups,
    uint32_t has_rht,
    const int8_t* rht_signs,
    uint32_t write_norm,
    uint32_t batch
) {
    if (ctx->d <= 4096u && (ctx->d % 128u == 0u)) {
        FusedRmsRhtQuantParams fp {
            ctx->d, ctx->eps, td_group_elems_from_gpb(groups_per_block), num_groups, has_rht, ctx->act_qmax, write_norm
        };
        uint32_t threads = (ctx->d / 128u) * 32u;
        twindragon_rmsnorm_rht64_quant_x<<<dim3(1, batch, 1), threads, 0, ctx->stream>>>(
            x_buf, norm_w, has_rht ? rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
            ctx->b_xnorm, ctx->b_xq8, ctx->b_xsc, fp
        );
    } else {
        RmsNormParams np { ctx->d, ctx->eps };
        twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(x_buf, norm_w, ctx->b_xnorm, np);
        RhtQuantParams qp { ctx->d, td_group_elems_from_gpb(groups_per_block), num_groups, has_rht, ctx->act_qmax };
        twindragon_rht64_quant_x<<<dim3((ctx->d + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
            ctx->b_xnorm, has_rht ? rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
            ctx->b_xq8, ctx->b_xsc, qp
        );
    }
}

static void launch_rmsnorm_quant(
    TwindragonCudaCtx* ctx, const float* x_buf, const float* norm_w, const CudaLinear& m, uint32_t write_norm, uint32_t batch
) {
    launch_rmsnorm_quant_raw(ctx, x_buf, norm_w, m.groups_per_block, m.num_groups, m.has_rht, m.rht_signs, write_norm, batch);
}

static inline uint32_t calc_splitk_splits(const TwindragonCudaCtx* ctx, uint32_t pos) {
    const uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
    if (ctx->head_dim != 128u || gqa_group < 1u || gqa_group > 16u || pos < 256u) return 1u;
    uint32_t target_blocks = (gqa_group == 1u) ? 256u : 128u;
    uint32_t n_splits = (target_blocks + ctx->n_kv_heads - 1u) / ctx->n_kv_heads;
    if (n_splits < 8u) n_splits = 8u;
    if (n_splits > TWINDRAGON_GQA_MAX_SPLITS) n_splits = TWINDRAGON_GQA_MAX_SPLITS;
    uint32_t max_by_len = (pos + 1u) / 32u;
    if (max_by_len < 4u) max_by_len = 4u;
    if (n_splits > max_by_len) n_splits = max_by_len;
    return n_splits;
}

static bool launch_linear_cublas_f16(
    TwindragonCudaCtx* ctx,
    const CudaLinear& m,
    float* out_f32,
    uint32_t add_residual,
    uint32_t batch,
    bool reuse_x_f16 = false
) {
    if (m.rows > 16384u || m.cols != m.num_blocks * 256u) return false;
    std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
    if (!ctx->cublas) {
        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
            ctx->cublas = nullptr;
            return false;
        }
        cublasSetStream(ctx->cublas, ctx->stream);
    }
    const size_t w_elems = size_t(m.rows) * size_t(m.cols);
    const size_t x_elems = size_t(batch) * size_t(m.cols);
    if (w_elems > ctx->d_w_f16_cap || x_elems > ctx->d_x_f16_cap) {
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t need = ((w_elems > ctx->d_w_f16_cap) ? (w_elems * sizeof(__half)) : 0)
                    + ((x_elems > ctx->d_x_f16_cap) ? (x_elems * sizeof(__half)) : 0);
        if (free_vram < need + (256ULL << 20)) return false;
        if (w_elems > ctx->d_w_f16_cap) {
            if (ctx->d_w_f16) cudaFree(ctx->d_w_f16);
            ctx->d_w_f16 = cuda_alloc_copy<__half>(nullptr, w_elems * sizeof(__half));
            ctx->d_w_f16_cap = w_elems;
        }
        if (x_elems > ctx->d_x_f16_cap) {
            if (ctx->d_x_f16) cudaFree(ctx->d_x_f16);
            ctx->d_x_f16 = cuda_alloc_copy<__half>(nullptr, x_elems * sizeof(__half));
            ctx->d_x_f16_cap = x_elems;
        }
    }
    if (!reuse_x_f16) {
        uint32_t group_elems = td_group_elems_from_gpb(m.groups_per_block);
        twindragon_dequant_xq8_to_f16<<<dim3((m.cols + 255u) / 256u, batch, 1), 128, 0, ctx->stream>>>(
            ctx->b_xq8, ctx->b_xsc, ctx->d_x_f16, m.cols, m.num_groups, group_elems
        );
    }
    HTwistMatvecParams mp { m.rows, m.num_blocks, m.block_stride, m.num_groups, m.groups_per_block, 0u, batch };
    dim3 dgrid((m.rows + 63u) / 64u, m.num_blocks * 2u, 1);
    switch (m.k_bits) {
        case 1u:  twindragon_dequant_htwist_to_f16<1u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 24u: twindragon_dequant_htwist_to_f16<24u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 60u: twindragon_dequant_htwist_to_f16<60u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 102u: twindragon_dequant_htwist_to_f16<102u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 103u: twindragon_dequant_htwist_to_f16<103u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 2u:  twindragon_dequant_htwist_to_f16<2u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 3u:  twindragon_dequant_htwist_to_f16<3u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        case 5u:  twindragon_dequant_htwist_to_f16<5u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
        default:  twindragon_dequant_htwist_to_f16<4u><<<dgrid, 256, 0, ctx->stream>>>(m.data, m.w_scales, ctx->d_w_f16, mp); break;
    }
    const float alpha = 1.0f;
    const float beta  = add_residual ? 1.0f : 0.0f;
    cublasStatus_t cst = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        int(m.rows), int(batch), int(m.cols),
        &alpha,
        ctx->d_w_f16, CUDA_R_16F, int(m.cols),
        ctx->d_x_f16, CUDA_R_16F, int(m.cols),
        &beta,
        out_f32, CUDA_R_32F, int(m.rows),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (cst == CUBLAS_STATUS_SUCCESS);
}

static void launch_linear_only(
    TwindragonCudaCtx* ctx, const CudaLinear& m, float* out_f32, uint32_t add_residual, uint32_t batch, cudaStream_t st = nullptr
) {
    if (!st) st = ctx->stream;
    if (batch >= 256u && st == ctx->stream && launch_linear_cublas_f16(ctx, m, out_f32, add_residual, batch, false)) {
        return;
    }
    HTwistMatvecParams mp { m.rows, m.num_blocks, m.block_stride, m.num_groups, m.groups_per_block, add_residual, batch };
    const int32_t* x4 = reinterpret_cast<const int32_t*>(ctx->b_xq8);
    if (batch == 1u) {
        uint32_t split_k = (add_residual != 0u && m.num_blocks >= 16u && m.rows <= 8192u)
            ? ((m.num_blocks >= 32u) ? 4u : 2u)
            : 1u;
        dim3 grid((m.rows + 3u) / 4u, split_k, 1);
        switch (m.k_bits) {
            case 1u: twindragon_htwist_dot_grouped_matvec<1u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 24u: twindragon_htwist_dot_grouped_matvec<24u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 60u: twindragon_htwist_dot_grouped_matvec<60u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 102u: twindragon_htwist_dot_grouped_matvec<102u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 103u: twindragon_htwist_dot_grouped_matvec<103u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 2u: twindragon_htwist_dot_grouped_matvec<2u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 3u: twindragon_htwist_dot_grouped_matvec<3u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 5u: twindragon_htwist_dot_grouped_matvec<5u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            default: twindragon_htwist_dot_grouped_matvec<4u><<<grid, 64, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
        }
    } else if (batch >= 96u || (batch >= 64u && m.rows > 8192u)) {
        dim3 grid((m.rows + 63u) / 64u, (batch + 63u) / 64u, 1);
        switch (m.k_bits) {
            case 1u: twindragon_htwist_dot_grouped_matmat_64x64<1u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 24u: twindragon_htwist_dot_grouped_matmat_64x64<24u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 60u: twindragon_htwist_dot_grouped_matmat_64x64<60u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 102u: twindragon_htwist_dot_grouped_matmat_64x64<102u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 103u: twindragon_htwist_dot_grouped_matmat_64x64<103u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 2u: twindragon_htwist_dot_grouped_matmat_64x64<2u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 3u: twindragon_htwist_dot_grouped_matmat_64x64<3u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            case 5u: twindragon_htwist_dot_grouped_matmat_64x64<5u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            default: twindragon_htwist_dot_grouped_matmat_64x64<4u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
        }
    } else {
        uint32_t split_k = 1u;
        if (m.num_blocks >= 8u && m.rows <= 4096u) {
            if (add_residual != 0u) {
                split_k = (m.num_blocks >= 16u && batch <= 32u) ? 8u : 4u;
            } else {
                split_k = (m.rows <= 1024u)
                    ? ((m.num_blocks >= 16u && batch <= 32u) ? 8u : 4u)
                    : ((m.num_blocks >= 16u && batch <= 32u) ? 4u : 2u);
                TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, size_t(batch) * size_t(m.rows) * sizeof(float), st));
            }
        } else if (m.num_blocks >= 8u && m.rows <= 8192u && batch <= 64u) {
            split_k = (m.num_blocks >= 16u && batch <= 32u) ? 4u : 2u;
            if (add_residual == 0u) {
                TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, size_t(batch) * size_t(m.rows) * sizeof(float), st));
            }
        }
        if (batch <= 16u) {
            dim3 grid((m.rows + 63u) / 64u, 1, split_k);
            switch (m.k_bits) {
                case 1u: twindragon_htwist_dot_grouped_matmat<1u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 24u: twindragon_htwist_dot_grouped_matmat<24u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 60u: twindragon_htwist_dot_grouped_matmat<60u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 102u: twindragon_htwist_dot_grouped_matmat<102u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 103u: twindragon_htwist_dot_grouped_matmat<103u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 2u: twindragon_htwist_dot_grouped_matmat<2u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 3u: twindragon_htwist_dot_grouped_matmat<3u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 5u: twindragon_htwist_dot_grouped_matmat<5u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                default: twindragon_htwist_dot_grouped_matmat<4u, 16u><<<grid, 128, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            }
        } else {
            dim3 grid((m.rows + 63u) / 64u, (batch + 31u) / 32u, split_k);
            switch (m.k_bits) {
                case 1u: twindragon_htwist_dot_grouped_matmat<1u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 24u: twindragon_htwist_dot_grouped_matmat<24u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 60u: twindragon_htwist_dot_grouped_matmat<60u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 102u: twindragon_htwist_dot_grouped_matmat<102u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 103u: twindragon_htwist_dot_grouped_matmat<103u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 2u: twindragon_htwist_dot_grouped_matmat<2u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 3u: twindragon_htwist_dot_grouped_matmat<3u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                case 5u: twindragon_htwist_dot_grouped_matmat<5u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
                default: twindragon_htwist_dot_grouped_matmat<4u, 32u><<<grid, 256, 0, st>>>(m.data, m.w_scales, x4, ctx->b_xsc, out_f32, mp); break;
            }
        }
    }
}

static void launch_batch_pass(
    TwindragonCudaCtx* ctx,
    const uint32_t* d_tokens,
    const uint32_t* d_pos,
    uint32_t batch,
    uint32_t start_pos,
    uint32_t compute_logits,
    uint32_t compute_argmax,
    uint32_t kv_offset = 0u,
    const uint32_t* d_slots = nullptr,
    uint32_t slot_stride = 0u,
    bool force_profile = false,
    uint32_t* argmax_out = nullptr,
    uint32_t verify_all = 0u,
    uint32_t layer_start = 0u,
    int32_t layer_end = -1
) {
    const uint32_t eff_layer_end = (layer_end < 0 || uint32_t(layer_end) > ctx->n_layers)
        ? ctx->n_layers
        : uint32_t(layer_end);
    if (d_tokens != nullptr && layer_start == 0u) {
        if (ctx->embed_bf16) {
            twindragon_embed_bf16<<<dim3((ctx->d + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
                ctx->embed_bf16, ctx->b_h, ctx->d, d_tokens
            );
        } else {
            EmbedHTwistParams ep {
                ctx->d, ctx->lm_head.num_blocks, ctx->lm_head.block_stride,
                ctx->lm_head.num_groups, ctx->lm_head.groups_per_block, ctx->lm_head.k_bits
            };
            uint32_t chunks = ctx->d / 4u;
            twindragon_embed_htwist<<<dim3((chunks + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
                ctx->lm_head.data, ctx->lm_head.w_scales, ctx->b_h, ep, d_tokens
            );
        }
    }

    const float inv_sqrt_hd = 1.0f / std::sqrt(float(ctx->head_dim));
    const uint32_t qk_tgs = ctx->n_q_heads + ctx->n_kv_heads;
    const uint32_t q_dim_tot = ctx->n_q_heads * ctx->head_dim;
    const uint32_t kv_dim_tot = ctx->n_kv_heads * ctx->head_dim;
    const bool is_slot_batch = (d_slots != nullptr);

    static const bool do_prof = (std::getenv("TWINDRAGON_CUDA_PROFILE") != nullptr);
    const bool prof_now = force_profile || (do_prof && (batch >= 64u) && (d_pos == nullptr) && !is_slot_batch);
    double prof_ms[9] = {0,0,0,0,0,0,0,0,0};
    cudaEvent_t pe[10] = {nullptr};
    if (prof_now) {
        for (int k = 0; k < 10; ++k) cudaEventCreate(&pe[k]);
    }
    auto mark = [&](int idx) { if (prof_now) cudaEventRecord(pe[idx], ctx->stream); };

    for (uint32_t l = layer_start; l < eff_layer_end; ++l) {
        mark(0);
        const auto& layer = ctx->layers[l];
        bool k_shared = same_quant_input(layer.q_proj, layer.k_proj);
        bool v_shared = same_quant_input(layer.q_proj, layer.v_proj);

        launch_rmsnorm_quant(ctx, ctx->b_h, layer.input_norm, layer.q_proj, (k_shared && v_shared) ? 0u : 1u, batch);

        const bool fused_qkv = (batch == 1u) && k_shared && v_shared
            && (layer.q_proj.k_bits == layer.k_proj.k_bits)
            && (layer.q_proj.k_bits == layer.v_proj.k_bits)
            && (layer.q_proj.groups_per_block == layer.k_proj.groups_per_block)
            && (layer.q_proj.groups_per_block == layer.v_proj.groups_per_block)
            && (layer.q_proj.num_blocks == layer.k_proj.num_blocks)
            && (layer.q_proj.num_blocks == layer.v_proj.num_blocks);

        if (fused_qkv) {
            uint32_t q_tgs = (layer.q_proj.rows + 3u) / 4u;
            uint32_t k_tgs = (layer.k_proj.rows + 3u) / 4u;
            uint32_t v_tgs = (layer.v_proj.rows + 3u) / 4u;
            HTwistQkvParams qkvp {
                layer.q_proj.rows, layer.k_proj.rows, layer.v_proj.rows,
                q_tgs, k_tgs,
                layer.q_proj.num_blocks, layer.q_proj.block_stride,
                layer.q_proj.num_groups, layer.q_proj.groups_per_block
            };
            const int32_t* x4 = reinterpret_cast<const int32_t*>(ctx->b_xq8);
            dim3 qkv_grid(q_tgs + k_tgs + v_tgs, 1, 1);
            const uint32_t qkv_threads = (layer.q_proj.num_blocks >= 8u) ? 128u : 64u;
            switch (layer.q_proj.k_bits) {
                case 1u: twindragon_htwist_qkv_matvec<1u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 24u: twindragon_htwist_qkv_matvec<24u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 60u: twindragon_htwist_qkv_matvec<60u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 102u: twindragon_htwist_qkv_matvec<102u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 103u: twindragon_htwist_qkv_matvec<103u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 2u: twindragon_htwist_qkv_matvec<2u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 3u: twindragon_htwist_qkv_matvec<3u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                case 5u: twindragon_htwist_qkv_matvec<5u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
                default: twindragon_htwist_qkv_matvec<4u><<<qkv_grid, qkv_threads, 0, ctx->stream>>>(layer.q_proj.data, layer.q_proj.w_scales, layer.q_bias, ctx->b_q, layer.k_proj.data, layer.k_proj.w_scales, layer.k_bias, ctx->b_k, layer.v_proj.data, layer.v_proj.w_scales, layer.v_bias, ctx->b_v, x4, ctx->b_xsc, qkvp); break;
            }
        } else if (batch >= 256u && k_shared && v_shared && launch_linear_cublas_f16(ctx, layer.q_proj, ctx->b_q, 0u, batch, false)) {
            if (layer.q_bias) {
                twindragon_add_bias_f32<<<dim3((q_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_bias, q_dim_tot);
            }
            if (!launch_linear_cublas_f16(ctx, layer.k_proj, ctx->b_k, 0u, batch, true)) {
                launch_linear_only(ctx, layer.k_proj, ctx->b_k, 0u, batch, ctx->stream);
            }
            if (layer.k_bias) {
                twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_bias, kv_dim_tot);
            }
            if (!launch_linear_cublas_f16(ctx, layer.v_proj, ctx->b_v, 0u, batch, true)) {
                launch_linear_only(ctx, layer.v_proj, ctx->b_v, 0u, batch, ctx->stream);
            }
            if (layer.v_bias) {
                twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_v, layer.v_bias, kv_dim_tot);
            }
        } else {
            if (k_shared || v_shared) {
                TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_fork, ctx->stream));
                if (k_shared) TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux1, ctx->ev_fork, 0));
                if (v_shared) TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux2, ctx->ev_fork, 0));
            }

            launch_linear_only(ctx, layer.q_proj, ctx->b_q, 0u, batch, ctx->stream);
            if (layer.q_bias) {
                twindragon_add_bias_f32<<<dim3((q_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_bias, q_dim_tot);
            }

            if (k_shared) {
                launch_linear_only(ctx, layer.k_proj, ctx->b_k, 0u, batch, ctx->stream_aux1);
                if (layer.k_bias) {
                    twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream_aux1>>>(ctx->b_k, layer.k_bias, kv_dim_tot);
                }
                TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join1, ctx->stream_aux1));
            }
            if (v_shared) {
                launch_linear_only(ctx, layer.v_proj, ctx->b_v, 0u, batch, ctx->stream_aux2);
                if (layer.v_bias) {
                    twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream_aux2>>>(ctx->b_v, layer.v_bias, kv_dim_tot);
                }
                TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join2, ctx->stream_aux2));
            }

            if (k_shared) TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join1, 0));
            if (v_shared) TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join2, 0));

            if (!k_shared) {
                launch_quant_x(ctx, layer.k_proj, ctx->b_xnorm, batch);
                launch_linear_only(ctx, layer.k_proj, ctx->b_k, 0u, batch, ctx->stream);
                if (layer.k_bias) {
                    twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_bias, kv_dim_tot);
                }
            }
            if (!v_shared) {
                launch_quant_x(ctx, layer.v_proj, ctx->b_xnorm, batch);
                launch_linear_only(ctx, layer.v_proj, ctx->b_v, 0u, batch, ctx->stream);
                if (layer.v_bias) {
                    twindragon_add_bias_f32<<<dim3((kv_dim_tot + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(ctx->b_v, layer.v_bias, kv_dim_tot);
                }
            }
        }
        mark(1); // end QKV

        const bool q_full = (layer.q_norm_len > ctx->head_dim);
        const bool k_full = (layer.k_norm_len > ctx->head_dim);
        const bool q_per_head = (layer.has_q_norm && !q_full);
        const bool k_per_head = (layer.has_k_norm && !k_full);
        const uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
        const bool use_quant_kv = (ctx->kv_mode != 0u && ctx->head_dim == 128u);
        const size_t kv_tok_bytes = kv_token_bytes(ctx);
        uint8_t* k_cache_base_u8 = reinterpret_cast<uint8_t*>(layer.k_cache) + size_t(kv_offset) * kv_tok_bytes;
        uint8_t* v_cache_base_u8 = reinterpret_cast<uint8_t*>(layer.v_cache) + size_t(kv_offset) * kv_tok_bytes;
        __half* k_cache_base = reinterpret_cast<__half*>(k_cache_base_u8);
        __half* v_cache_base = reinterpret_cast<__half*>(v_cache_base_u8);
        __half* k_scales_base = layer.k_scales ? (layer.k_scales + size_t(kv_offset) * (ctx->n_kv_heads * 2u)) : nullptr;
        __half* v_scales_base = layer.v_scales ? (layer.v_scales + size_t(kv_offset) * (ctx->n_kv_heads * 2u)) : nullptr;

        if (is_slot_batch) {
            if (use_quant_kv) {
                if (q_full) {
                    RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                    twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_norm, ctx->b_q, np);
                }
                if (k_full) {
                    RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                    twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_norm, ctx->b_k, np);
                }
                QkRopeKvQuantParams qkp {
                    ctx->n_q_heads, ctx->n_kv_heads, 0u,
                    q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps, ctx->kv_mode
                };
                twindragon_qk_norm_rope_kv_write_quant_hd128<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                    ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin,
                    reinterpret_cast<uint8_t*>(layer.k_cache), reinterpret_cast<uint8_t*>(layer.v_cache),
                    layer.k_scales, layer.v_scales, d_pos, d_slots, slot_stride, qkp
                );
                mark(2);
                GqaQuantParams gqp {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups,
                    layer.o_proj.has_rht, ctx->act_qmax, ctx->kv_mode
                };
                uint32_t gqa_threads = (batch < 16u && start_pos >= 128u)
                    ? 512u
                    : ((start_pos >= 64u) ? 256u : ((start_pos >= 16u) ? 128u : 32u));
                twindragon_gqa_quant_rht64_quant_x_hd128<<<dim3(ctx->n_q_heads, batch, 1), gqa_threads, 0, ctx->stream>>>(
                    ctx->b_q, reinterpret_cast<const uint8_t*>(layer.k_cache), reinterpret_cast<const uint8_t*>(layer.v_cache),
                    layer.k_scales, layer.v_scales,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, d_pos, d_slots, slot_stride, gqp
                );
            } else {
                const uint32_t sp_len = ctx->shared_prefix_len;
                if (!q_full && !k_full) {
                    QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, sp_len, q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps };
                    twindragon_qk_norm_rope_kv_write_slots<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                        ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin,
                        layer.k_cache, layer.v_cache, d_pos, d_slots, slot_stride, qkp
                    );
                } else if (!q_per_head && !k_per_head) {
                    QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, sp_len, q_full ? 1u : 0u, k_full ? 1u : 0u, ctx->eps };
                    twindragon_qk_norm_full_rope_kv_write_slots<<<dim3(2, batch, 1), 256, 0, ctx->stream>>>(
                        ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin,
                        layer.k_cache, layer.v_cache, d_pos, d_slots, slot_stride, qkp
                    );
                } else {
                    if (q_full) {
                        RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                        twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_norm, ctx->b_q, np);
                    }
                    if (k_full) {
                        RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                        twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_norm, ctx->b_k, np);
                    }
                    QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, sp_len, q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps };
                    twindragon_qk_norm_rope_kv_write_slots<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                        ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin,
                        layer.k_cache, layer.v_cache, d_pos, d_slots, slot_stride, qkp
                    );
                }
                mark(2);
                if (sp_len > 0u && ctx->head_dim == 128u && gqa_group >= 1u && gqa_group <= 16u && ctx->b_batch_gqa_part_m) {
                    const uint32_t ns_c = calc_cascade_prefix_splits(ctx, batch, sp_len);
                    GqaSplitKParams gsp {
                        ctx->n_q_heads, ctx->n_kv_heads, sp_len, inv_sqrt_hd, ns_c,
                        td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax, 0u
                    };
                    if (batch * gqa_group >= 4u) {
                        twindragon_gqa_cascade_prefix_tc_s1<<<dim3(ctx->n_kv_heads, ns_c, (batch * gqa_group + 63u) / 64u), 128, 0, ctx->stream>>>(
                            ctx->b_q, layer.k_cache, layer.v_cache,
                            ctx->b_batch_gqa_part_m, ctx->b_batch_gqa_part_l, ctx->b_batch_gqa_part_o,
                            batch, gsp
                        );
                    } else {
                        twindragon_gqa_cascade_prefix_s1<<<dim3(ctx->n_kv_heads, ns_c, (batch + 3u) / 4u), gqa_group * 32u, 0, ctx->stream>>>(
                            ctx->b_q, layer.k_cache, layer.v_cache,
                            ctx->b_batch_gqa_part_m, ctx->b_batch_gqa_part_l, ctx->b_batch_gqa_part_o,
                            batch, gsp
                        );
                    }
                    twindragon_gqa_cascade_suffix_merge_s2<<<dim3(ctx->n_q_heads, batch, 1), 32, 0, ctx->stream>>>(
                        ctx->b_q, layer.k_cache, layer.v_cache,
                        ctx->b_batch_gqa_part_m, ctx->b_batch_gqa_part_l, ctx->b_batch_gqa_part_o,
                        layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                        ctx->b_xq8, ctx->b_xsc, d_pos, d_slots, slot_stride, gsp
                    );
                } else if (ctx->head_dim == 128u && gqa_group >= 2u && gqa_group <= 16u && ctx->b_batch_gqa_part_m) {
                    const uint32_t ns_b = calc_batch_gqa_splits(ctx, batch, start_pos);
                    if (ns_b > 1u) {
                        GqaSplitKParams gsp {
                            ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd, ns_b,
                            td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax, 0u
                        };
                        twindragon_gqa_grouped_slots_splitk_s1<<<dim3(ctx->n_kv_heads, batch, ns_b), gqa_group * 32u, 0, ctx->stream>>>(
                            ctx->b_q, layer.k_cache, layer.v_cache,
                            ctx->b_batch_gqa_part_m, ctx->b_batch_gqa_part_l, ctx->b_batch_gqa_part_o,
                            d_pos, d_slots, slot_stride, gsp
                        );
                        twindragon_gqa_grouped_slots_splitk_s2<<<dim3(ctx->n_q_heads, batch, 1), 32, 0, ctx->stream>>>(
                            ctx->b_batch_gqa_part_m, ctx->b_batch_gqa_part_l, ctx->b_batch_gqa_part_o,
                            layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                            ctx->b_xq8, ctx->b_xsc, gsp
                        );
                    } else {
                        GqaFusedQuantParams gfp {
                            ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                            td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax
                        };
                        twindragon_gqa_grouped_slots_hd128<<<dim3(ctx->n_kv_heads, batch, 1), gqa_group * 32u, 0, ctx->stream>>>(
                            ctx->b_q, layer.k_cache, layer.v_cache,
                            layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                            ctx->b_xq8, ctx->b_xsc, d_pos, d_slots, slot_stride, gfp
                        );
                    }
                } else if (ctx->head_dim == 128u) {
                    GqaFusedQuantParams gfp {
                        ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                        td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax
                    };
                    uint32_t gqa_threads = (batch < 16u && start_pos >= 128u)
                        ? 512u
                        : ((start_pos >= 64u) ? 256u : ((start_pos >= 16u) ? 128u : 32u));
                    twindragon_gqa_decode_slots_hd128<<<dim3(ctx->n_q_heads, batch, 1), gqa_threads, 0, ctx->stream>>>(
                        ctx->b_q, layer.k_cache, layer.v_cache,
                        layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                        ctx->b_xq8, ctx->b_xsc, d_pos, d_slots, slot_stride, gfp
                    );
                } else {
                    GqaAttnParams ap { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, 0u, inv_sqrt_hd };
                    twindragon_gqa_attention_f16_slots<<<dim3(ctx->n_q_heads, batch, 1), 32, 0, ctx->stream>>>(
                        ctx->b_q, layer.k_cache, layer.v_cache, ctx->b_attn, d_pos, d_slots, slot_stride, ap
                    );
                    launch_quant_x(ctx, layer.o_proj, ctx->b_attn, batch);
                }
            }
        } else {
        const uint32_t n_splits_dec = (batch == 1u) ? calc_splitk_splits(ctx, start_pos) : 1u;
        const bool use_splitk = (batch == 1u && n_splits_dec > 1u);
        const bool fused_qk_gqa = (!use_quant_kv && batch == 1u && ctx->head_dim == 128u && !q_full && !k_full && !use_splitk);

        if (use_quant_kv) {
            if (q_full) {
                RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_norm, ctx->b_q, np);
            }
            if (k_full) {
                RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_norm, ctx->b_k, np);
            }
            QkRopeKvQuantParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, start_pos,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps, ctx->kv_mode
            };
            twindragon_qk_norm_rope_kv_write_quant_hd128<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin,
                k_cache_base_u8, v_cache_base_u8, k_scales_base, v_scales_base, d_pos, nullptr, 0u, qkp
            );
            mark(2); // end QK-Norm+RoPE+QuantKV

            if (use_splitk) {
                GqaSplitKParams gsp {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd, n_splits_dec,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups,
                    layer.o_proj.has_rht, ctx->act_qmax, ctx->kv_mode
                };
                twindragon_gqa_quant_grouped_splitk_s1<<<dim3(ctx->n_kv_heads, n_splits_dec, 1), gqa_group * 32u, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base_u8, v_cache_base_u8, k_scales_base, v_scales_base,
                    ctx->b_gqa_part_m, ctx->b_gqa_part_l, ctx->b_gqa_part_o, d_pos, gsp
                );
                twindragon_gqa_grouped_splitk_s2<<<dim3(ctx->n_q_heads, 1, 1), 32, 0, ctx->stream>>>(
                    ctx->b_gqa_part_m, ctx->b_gqa_part_l, ctx->b_gqa_part_o,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, gsp
                );
            } else {
                GqaQuantParams gqp {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups,
                    layer.o_proj.has_rht, ctx->act_qmax, ctx->kv_mode
                };
                uint32_t max_pos = start_pos + batch - 1u;
                uint32_t gqa_threads = (batch == 1u)
                    ? ((max_pos >= 256u) ? 512u : ((max_pos >= 64u) ? 256u : ((max_pos >= 16u) ? 128u : 32u)))
                    : ((max_pos >= 64u) ? 128u : 32u);
                twindragon_gqa_quant_rht64_quant_x_hd128<<<dim3(ctx->n_q_heads, batch, 1), gqa_threads, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base_u8, v_cache_base_u8, k_scales_base, v_scales_base,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, d_pos, nullptr, 0u, gqp
                );
            }
        } else if (fused_qk_gqa) {
            uint32_t gqa_threads = (start_pos >= 256u) ? 512u : ((start_pos >= 64u) ? 256u : ((start_pos >= 16u) ? 128u : 32u));
            GqaFusedQkRopeParams fgqp {
                ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps,
                td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax
            };
            twindragon_gqa_fused_qk_rope_rht64_quant_hd128<<<dim3(ctx->n_q_heads, 1, 1), gqa_threads, 0, ctx->stream>>>(
                ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm,
                ctx->rope_cos, ctx->rope_sin, k_cache_base, v_cache_base,
                layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                ctx->b_xq8, ctx->b_xsc, d_pos, fgqp
            );
        } else {
            if (!q_full && !k_full) {
                QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos, q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps };
                twindragon_qk_norm_rope_kv_write<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                    ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin, k_cache_base, v_cache_base, d_pos, qkp
                );
            } else if (!q_per_head && !k_per_head) {
                QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos, q_full ? 1u : 0u, k_full ? 1u : 0u, ctx->eps };
                twindragon_qk_norm_full_rope_kv_write<<<dim3(2, batch, 1), 256, 0, ctx->stream>>>(
                    ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin, k_cache_base, v_cache_base, d_pos, qkp
                );
            } else {
                if (q_full) {
                    RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                    twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_q, layer.q_norm, ctx->b_q, np);
                }
                if (k_full) {
                    RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                    twindragon_rmsnorm_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_k, layer.k_norm, ctx->b_k, np);
                }
                QkRopeKvParams qkp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos, q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps };
                twindragon_qk_norm_rope_kv_write<<<dim3(qk_tgs, batch, 1), 32, 0, ctx->stream>>>(
                    ctx->b_q, ctx->b_k, ctx->b_v, layer.q_norm, layer.k_norm, ctx->rope_cos, ctx->rope_sin, k_cache_base, v_cache_base, d_pos, qkp
                );
            }
            mark(2); // end QK-Norm+RoPE+KV

            if (use_splitk) {
                GqaSplitKParams gsp {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd, n_splits_dec,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax, 0u
                };
                twindragon_gqa_grouped_splitk_s1<<<dim3(ctx->n_kv_heads, n_splits_dec, 1), gqa_group * 32u, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base, v_cache_base, ctx->b_gqa_part_m, ctx->b_gqa_part_l, ctx->b_gqa_part_o, d_pos, gsp
                );
                twindragon_gqa_grouped_splitk_s2<<<dim3(ctx->n_q_heads, 1, 1), 32, 0, ctx->stream>>>(
                    ctx->b_gqa_part_m, ctx->b_gqa_part_l, ctx->b_gqa_part_o,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, gsp
                );
            } else if (ctx->head_dim == 128u && batch >= 16u) {
                GqaFlashPrefillParams fap {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, batch, inv_sqrt_hd,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax
                };
                twindragon_flash_attn_prefill_hd128<<<dim3(ctx->n_q_heads, (batch + 63u) / 64u, 1), 128, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base, v_cache_base,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, fap
                );
            } else if (ctx->head_dim == 128u) {
                GqaFusedQuantParams gfp {
                    ctx->n_q_heads, ctx->n_kv_heads, start_pos, inv_sqrt_hd,
                    td_group_elems_from_gpb(layer.o_proj.groups_per_block), layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax
                };
                uint32_t max_pos = start_pos + batch - 1u;
                uint32_t gqa_threads = (batch == 1u)
                    ? ((max_pos >= 256u) ? 512u : ((max_pos >= 64u) ? 256u : ((max_pos >= 16u) ? 128u : 32u)))
                    : ((max_pos >= 64u) ? 128u : 32u);
                twindragon_gqa_rht64_quant_x_hd128<<<dim3(ctx->n_q_heads, batch, 1), gqa_threads, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base, v_cache_base,
                    layer.o_proj.has_rht ? layer.o_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, d_pos, gfp
                );
            } else {
                GqaAttnParams ap { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos, inv_sqrt_hd };
                twindragon_gqa_attention_f16<<<dim3(ctx->n_q_heads, batch, 1), 32, 0, ctx->stream>>>(
                    ctx->b_q, k_cache_base, v_cache_base, ctx->b_attn, d_pos, ap
                );
                launch_quant_x(ctx, layer.o_proj, ctx->b_attn, batch);
            }
        }
        }
        mark(3); // end Attention

        launch_linear_only(ctx, layer.o_proj, ctx->b_h, 1u, batch, ctx->stream);
        mark(4); // end O-proj

        if (!layer.is_moe) {
            bool up_shared = same_quant_input(layer.gate_proj, layer.up_proj);
            launch_rmsnorm_quant(ctx, ctx->b_h, layer.post_attn_norm, layer.gate_proj, up_shared ? 0u : 1u, batch);
            if (up_shared) {
                TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_fork, ctx->stream));
                TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux1, ctx->ev_fork, 0));
                launch_linear_only(ctx, layer.gate_proj, ctx->b_gate, 0u, batch, ctx->stream);
                launch_linear_only(ctx, layer.up_proj, ctx->b_up, 0u, batch, ctx->stream_aux1);
                TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join1, ctx->stream_aux1));
                TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join1, 0));
            } else {
                launch_linear_only(ctx, layer.gate_proj, ctx->b_gate, 0u, batch, ctx->stream);
                launch_quant_x(ctx, layer.up_proj, ctx->b_xnorm, batch);
                launch_linear_only(ctx, layer.up_proj, ctx->b_up, 0u, batch, ctx->stream);
            }
            RhtQuantParams swp {
                layer.down_proj.cols, td_group_elems_from_gpb(layer.down_proj.groups_per_block),
                layer.down_proj.num_groups, layer.down_proj.has_rht, ctx->act_qmax
            };
            twindragon_swiglu_rht64_quant_x<<<dim3((layer.down_proj.cols + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
                ctx->b_gate, ctx->b_up,
                layer.down_proj.has_rht ? layer.down_proj.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                ctx->b_xq8, ctx->b_xsc, swp
            );
            launch_linear_only(ctx, layer.down_proj, ctx->b_h, 1u, batch, ctx->stream);
        } else {
            const auto& moe = layer.moe;
            const uint32_t eff_top_k = (ctx->moe_top_k_override > 0u && ctx->moe_top_k_override < moe.top_k)
                ? ctx->moe_top_k_override
                : moe.top_k;
            const uint32_t pairs = batch * eff_top_k;
            const float eff_top_p = ctx->moe_top_p;
            const uint32_t eff_min_k = (ctx->moe_min_k > 0u) ? ctx->moe_min_k : 1u;

            if (batch == 1u && (ctx->d % 128u == 0u) && moe.num_experts <= 128u) {
                FusedRmsRhtMoeRouterParams frp {
                    ctx->d, ctx->eps, td_group_elems_from_gpb(moe.exp_gate.groups_per_block),
                    moe.exp_gate.num_groups, moe.exp_gate.has_rht, ctx->act_qmax,
                    moe.has_shared_expert ? 1u : 0u, moe.num_experts, eff_top_k, moe.norm_topk_prob,
                    eff_top_p, eff_min_k
                };
                twindragon_moe_norm_quant_router_topk<<<dim3(moe.num_experts + 1u, 1, 1), 128, 0, ctx->stream>>>(
                    ctx->b_h, layer.post_attn_norm,
                    moe.exp_gate.has_rht ? moe.exp_gate.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    moe.router_gate_f16, ctx->b_xnorm, ctx->b_xq8, ctx->b_xsc,
                    ctx->b_router_logits, ctx->d_router_counter, ctx->b_topk_ids, ctx->b_topk_weights, frp
                );
            } else if (batch >= 128u && moe.num_experts <= 256u && (ctx->d % 32u == 0u)) {
                // High-throughput Split-K FP16 Tensor Core 64x64 Router GEMM (saturates all 132 H200 SMs!)
                launch_rmsnorm_quant_raw(
                    ctx, ctx->b_h, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs, 1u, batch
                );
                uint32_t rgx = (moe.num_experts + 63u) / 64u;
                uint32_t rgy = (batch + 63u) / 64u;
                uint32_t r_splits = 1u;
                if (rgx * rgy < 64u && ctx->d >= 512u) {
                    r_splits = (128u + rgx * rgy - 1u) / (rgx * rgy);
                    if (r_splits > 8u) r_splits = 8u;
                    uint32_t max_sp = ctx->d / 128u;
                    if (r_splits > max_sp) r_splits = max_sp;
                }
                if (r_splits > 1u) {
                    TWINDRAGON_CUDA_CHECK(cudaMemsetAsync(
                        ctx->b_router_logits, 0, size_t(batch) * moe.num_experts * sizeof(float), ctx->stream
                    ));
                }
                twindragon_moe_router_gemm_f16<<<dim3(rgx, rgy, r_splits), 256, 0, ctx->stream>>>(
                    ctx->b_xnorm, moe.router_gate_f16, ctx->b_router_logits, ctx->d, moe.num_experts, batch
                );
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                uint32_t topk_threads = (moe.num_experts <= 128u) ? 32u : 256u;
                twindragon_moe_router_topk_from_logits<<<dim3(1, batch, 1), topk_threads, 0, ctx->stream>>>(
                    ctx->b_router_logits, ctx->b_topk_ids, ctx->b_topk_weights, rp
                );
            } else if (batch >= 2u && moe.num_experts <= 256u && (ctx->d % 4u == 0u)) {
                // High-occupancy 4-token-per-block Router for b=2..255 (100% H100 SM saturation!)
                launch_rmsnorm_quant_raw(
                    ctx, ctx->b_h, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs, 1u, batch
                );
                twindragon_moe_router_matvec_4tok<<<dim3(moe.num_experts, (batch + 3u) / 4u, 1), 128, 0, ctx->stream>>>(
                    ctx->b_xnorm, moe.router_gate_f16, ctx->b_router_logits, ctx->d, moe.num_experts, batch
                );
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                uint32_t topk_threads = (moe.num_experts <= 128u) ? 32u : 256u;
                twindragon_moe_router_topk_from_logits<<<dim3(1, batch, 1), topk_threads, 0, ctx->stream>>>(
                    ctx->b_router_logits, ctx->b_topk_ids, ctx->b_topk_weights, rp
                );
            } else if (batch < 16u && moe.num_experts <= 256u) {
                FusedRmsRhtMoeRouterParams frp {
                    ctx->d, ctx->eps, td_group_elems_from_gpb(moe.exp_gate.groups_per_block),
                    moe.exp_gate.num_groups, moe.exp_gate.has_rht, ctx->act_qmax,
                    moe.has_shared_expert ? 1u : 0u, moe.num_experts, eff_top_k, moe.norm_topk_prob,
                    eff_top_p, eff_min_k
                };
                twindragon_rmsnorm_rht64_quant_moe_router<<<dim3(1, batch, 1), 256, size_t(ctx->d) * sizeof(float), ctx->stream>>>(
                    ctx->b_h, layer.post_attn_norm,
                    moe.exp_gate.has_rht ? moe.exp_gate.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    moe.router_gate, ctx->b_xnorm, ctx->b_xq8, ctx->b_xsc, ctx->b_topk_ids, ctx->b_topk_weights, frp
                );
            } else {
                launch_rmsnorm_quant_raw(
                    ctx, ctx->b_h, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs, 1u, batch
                );
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                twindragon_moe_router_topk<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(
                    ctx->b_xnorm, moe.router_gate, ctx->b_topk_ids, ctx->b_topk_weights, rp
                );
            }
            mark(5); // end PostAttn RMSNorm+Router+TopK

            const bool use_moe_matmat  = (batch >= ctx->moe_matmat_min_batch && moe.num_experts <= 256u);
            const bool use_moe_imma64  = (use_moe_matmat && (pairs >= moe.num_experts * 18u));
            const uint32_t tile_n_step = use_moe_imma64 ? 64u : 16u;
            const bool fused_gu = (moe.exp_gate.k_bits == moe.exp_up.k_bits)
                && (moe.exp_gate.groups_per_block == moe.exp_up.groups_per_block)
                && (moe.exp_gate.data_stride == moe.exp_up.data_stride)
                && (moe.exp_gate.scale_stride == moe.exp_up.scale_stride);
            const int32_t* x4 = reinterpret_cast<const int32_t*>(ctx->b_xq8);
            const uint32_t spec_budget = (verify_all != 0u) ? ctx->moe_spec_budget : 0u;
            const uint32_t cap_exp = (spec_budget > 0u && spec_budget < moe.num_experts) ? spec_budget : moe.num_experts;
            uint32_t max_tiles = cap_exp + (pairs / tile_n_step);
            if (max_tiles > pairs) max_tiles = pairs;
            bool pre_swiglu = false;

            if (use_moe_matmat) {
                MoeBucketParams bp { pairs, moe.num_experts, tile_n_step, spec_budget };
                twindragon_moe_bucket_tokens<<<1, 256, 0, ctx->stream>>>(
                    ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs,
                    ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, bp
                );
                uint32_t gu_mtgs_x = (moe.moe_inter + 63u) / 64u;
                dim3 ggrid(gu_mtgs_x, max_tiles, 1);
                HTwistMoeMatmatParams gp {
                    moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                    moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                    moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k, 0u
                };
                if (fused_gu && use_moe_imma64) {
                    pre_swiglu = true;
                    switch (moe.exp_gate.k_bits) {
                        case 1u: twindragon_htwist_moe_gate_up_silu_imma64<1u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 24u: twindragon_htwist_moe_gate_up_silu_imma64<24u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 60u: twindragon_htwist_moe_gate_up_silu_imma64<60u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 102u: twindragon_htwist_moe_gate_up_silu_imma64<102u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 103u: twindragon_htwist_moe_gate_up_silu_imma64<103u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 2u: twindragon_htwist_moe_gate_up_silu_imma64<2u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 3u: twindragon_htwist_moe_gate_up_silu_imma64<3u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 5u: twindragon_htwist_moe_gate_up_silu_imma64<5u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        default: twindragon_htwist_moe_gate_up_silu_imma64<4u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                    }
                } else if (fused_gu && !use_moe_imma64) {
                    pre_swiglu = true;
                    switch (moe.exp_gate.k_bits) {
                        case 1u: twindragon_htwist_moe_gate_up_silu_imma<1u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 24u: twindragon_htwist_moe_gate_up_silu_imma<24u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 60u: twindragon_htwist_moe_gate_up_silu_imma<60u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 102u: twindragon_htwist_moe_gate_up_silu_imma<102u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 103u: twindragon_htwist_moe_gate_up_silu_imma<103u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 2u: twindragon_htwist_moe_gate_up_silu_imma<2u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 3u: twindragon_htwist_moe_gate_up_silu_imma<3u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        case 5u: twindragon_htwist_moe_gate_up_silu_imma<5u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                        default: twindragon_htwist_moe_gate_up_silu_imma<4u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_moe_gate, gp); break;
                    }
                } else {
                    HTwistMoeMatmatParams up {
                        moe.exp_up.rows, moe.exp_up.num_blocks, moe.exp_up.block_stride,
                        moe.exp_up.num_groups, moe.exp_up.groups_per_block,
                        moe.exp_up.data_stride, moe.exp_up.scale_stride, eff_top_k, 0u
                    };
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_fork, ctx->stream));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux1, ctx->ev_fork, 0));
                    if (use_moe_imma64) {
                        switch (moe.exp_gate.k_bits) {
                            case 1u: twindragon_htwist_moe_matmat_imma64<1u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 24u: twindragon_htwist_moe_matmat_imma64<24u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 60u: twindragon_htwist_moe_matmat_imma64<60u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 102u: twindragon_htwist_moe_matmat_imma64<102u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 103u: twindragon_htwist_moe_matmat_imma64<103u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 2u: twindragon_htwist_moe_matmat_imma64<2u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 3u: twindragon_htwist_moe_matmat_imma64<3u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 5u: twindragon_htwist_moe_matmat_imma64<5u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            default: twindragon_htwist_moe_matmat_imma64<4u><<<ggrid, 256, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                        }
                        switch (moe.exp_up.k_bits) {
                            case 1u: twindragon_htwist_moe_matmat_imma64<1u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 24u: twindragon_htwist_moe_matmat_imma64<24u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 60u: twindragon_htwist_moe_matmat_imma64<60u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 102u: twindragon_htwist_moe_matmat_imma64<102u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 103u: twindragon_htwist_moe_matmat_imma64<103u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 2u: twindragon_htwist_moe_matmat_imma64<2u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 3u: twindragon_htwist_moe_matmat_imma64<3u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 5u: twindragon_htwist_moe_matmat_imma64<5u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            default: twindragon_htwist_moe_matmat_imma64<4u><<<ggrid, 256, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                        }
                    } else {
                        switch (moe.exp_gate.k_bits) {
                            case 1u: twindragon_htwist_moe_matmat_imma<1u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 24u: twindragon_htwist_moe_matmat_imma<24u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 60u: twindragon_htwist_moe_matmat_imma<60u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 102u: twindragon_htwist_moe_matmat_imma<102u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 103u: twindragon_htwist_moe_matmat_imma<103u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 2u: twindragon_htwist_moe_matmat_imma<2u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 3u: twindragon_htwist_moe_matmat_imma<3u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            case 5u: twindragon_htwist_moe_matmat_imma<5u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                            default: twindragon_htwist_moe_matmat_imma<4u><<<ggrid, 128, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_gate, gp); break;
                        }
                        switch (moe.exp_up.k_bits) {
                            case 1u: twindragon_htwist_moe_matmat_imma<1u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 24u: twindragon_htwist_moe_matmat_imma<24u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 60u: twindragon_htwist_moe_matmat_imma<60u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 102u: twindragon_htwist_moe_matmat_imma<102u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 103u: twindragon_htwist_moe_matmat_imma<103u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 2u: twindragon_htwist_moe_matmat_imma<2u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 3u: twindragon_htwist_moe_matmat_imma<3u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            case 5u: twindragon_htwist_moe_matmat_imma<5u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                            default: twindragon_htwist_moe_matmat_imma<4u><<<ggrid, 128, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, nullptr, ctx->b_moe_up, up); break;
                        }
                    }
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join1, ctx->stream_aux1));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join1, 0));
                }
            } else {
                if (spec_budget > 0u && moe.num_experts <= 256u) {
                    // Opt-in MoE-Spec budget pruning on the streaming matvec path
                    MoeBucketParams bp { pairs, moe.num_experts, tile_n_step, spec_budget };
                    twindragon_moe_bucket_tokens<<<1, 256, 0, ctx->stream>>>(
                        ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs,
                        ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, bp
                    );
                }
                uint32_t gu_tgs_x = (moe.moe_inter + 3u) / 4u;
                if (fused_gu) {
                    pre_swiglu = true;
                    HTwistMoeGateUpParams gup {
                        moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k, 1u
                    };
                    dim3 ggrid(gu_tgs_x, 1, pairs);
                    switch (moe.exp_gate.k_bits) {
                        case 1u: twindragon_htwist_moe_gate_up_matvec<1u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 24u: twindragon_htwist_moe_gate_up_matvec<24u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 60u: twindragon_htwist_moe_gate_up_matvec<60u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 102u: twindragon_htwist_moe_gate_up_matvec<102u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 103u: twindragon_htwist_moe_gate_up_matvec<103u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 2u: twindragon_htwist_moe_gate_up_matvec<2u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 3u: twindragon_htwist_moe_gate_up_matvec<3u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        case 5u: twindragon_htwist_moe_gate_up_matvec<5u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                        default: twindragon_htwist_moe_gate_up_matvec<4u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_up, gup); break;
                    }
                } else {
                    dim3 ggrid(gu_tgs_x, 1, pairs);
                    HTwistMoeGateUpParams gp {
                        moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k, 0u
                    };
                    HTwistMoeGateUpParams up {
                        moe.exp_up.rows, moe.exp_up.num_blocks, moe.exp_up.block_stride,
                        moe.exp_up.num_groups, moe.exp_up.groups_per_block,
                        moe.exp_up.data_stride, moe.exp_up.scale_stride, eff_top_k, 0u
                    };
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_fork, ctx->stream));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux1, ctx->ev_fork, 0));
                    switch (moe.exp_gate.k_bits) {
                        case 1u: twindragon_htwist_moe_gate_up_matvec<1u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 24u: twindragon_htwist_moe_gate_up_matvec<24u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 60u: twindragon_htwist_moe_gate_up_matvec<60u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 102u: twindragon_htwist_moe_gate_up_matvec<102u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 103u: twindragon_htwist_moe_gate_up_matvec<103u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 2u: twindragon_htwist_moe_gate_up_matvec<2u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 3u: twindragon_htwist_moe_gate_up_matvec<3u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        case 5u: twindragon_htwist_moe_gate_up_matvec<5u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                        default: twindragon_htwist_moe_gate_up_matvec<4u><<<ggrid, 64, 0, ctx->stream>>>(moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.data, moe.exp_gate.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_gate, ctx->b_moe_gate, gp); break;
                    }
                    switch (moe.exp_up.k_bits) {
                        case 1u: twindragon_htwist_moe_gate_up_matvec<1u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 24u: twindragon_htwist_moe_gate_up_matvec<24u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 60u: twindragon_htwist_moe_gate_up_matvec<60u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 102u: twindragon_htwist_moe_gate_up_matvec<102u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 103u: twindragon_htwist_moe_gate_up_matvec<103u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 2u: twindragon_htwist_moe_gate_up_matvec<2u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 3u: twindragon_htwist_moe_gate_up_matvec<3u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        case 5u: twindragon_htwist_moe_gate_up_matvec<5u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                        default: twindragon_htwist_moe_gate_up_matvec<4u><<<ggrid, 64, 0, ctx->stream_aux1>>>(moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.data, moe.exp_up.w_scales, x4, ctx->b_xsc, ctx->b_topk_ids, ctx->b_moe_up, ctx->b_moe_up, up); break;
                    }
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join1, ctx->stream_aux1));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join1, 0));
                }
            }
            mark(6); // end MoE Gate+Up+SiLU

            MoeSwiGluQuantParams msp {
                moe.exp_down.cols, td_group_elems_from_gpb(moe.exp_down.groups_per_block),
                moe.exp_down.num_groups, moe.exp_down.has_rht, ctx->act_qmax
            };
            twindragon_moe_swiglu_rht64_quant_x<<<dim3((moe.exp_down.cols + 127u) / 128u, pairs, 1), 128, 0, ctx->stream>>>(
                ctx->b_moe_gate, pre_swiglu ? nullptr : ctx->b_moe_up,
                moe.exp_down.has_rht ? moe.exp_down.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                ctx->b_topk_ids, ctx->b_moe_xq8, ctx->b_moe_xsc, msp
            );
            mark(7); // end MoE SwiGLU-RHT-Quant

            const int32_t* mx4 = reinterpret_cast<const int32_t*>(ctx->b_moe_xq8);
            if (use_moe_matmat) {
                uint32_t dn_mtgs_x = (ctx->d + 63u) / 64u;
                dim3 dgrid(dn_mtgs_x, max_tiles, 1);
                HTwistMoeMatmatParams dp {
                    moe.exp_down.rows, moe.exp_down.num_blocks, moe.exp_down.block_stride,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block,
                    moe.exp_down.data_stride, moe.exp_down.scale_stride, eff_top_k, 1u
                };
                if (use_moe_imma64) {
                    switch (moe.exp_down.k_bits) {
                        case 1u: twindragon_htwist_moe_matmat_imma64<1u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 24u: twindragon_htwist_moe_matmat_imma64<24u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 60u: twindragon_htwist_moe_matmat_imma64<60u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 102u: twindragon_htwist_moe_matmat_imma64<102u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 103u: twindragon_htwist_moe_matmat_imma64<103u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 2u: twindragon_htwist_moe_matmat_imma64<2u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 3u: twindragon_htwist_moe_matmat_imma64<3u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 5u: twindragon_htwist_moe_matmat_imma64<5u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        default: twindragon_htwist_moe_matmat_imma64<4u><<<dgrid, 256, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                    }
                } else {
                    // Fused weighted atomicAdd scatter-reduce straight into ctx->b_h (zero b_moe_down traffic!)
                    switch (moe.exp_down.k_bits) {
                        case 1u: twindragon_htwist_moe_matmat_imma<1u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 24u: twindragon_htwist_moe_matmat_imma<24u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 60u: twindragon_htwist_moe_matmat_imma<60u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 102u: twindragon_htwist_moe_matmat_imma<102u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 103u: twindragon_htwist_moe_matmat_imma<103u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 2u: twindragon_htwist_moe_matmat_imma<2u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 3u: twindragon_htwist_moe_matmat_imma<3u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        case 5u: twindragon_htwist_moe_matmat_imma<5u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                        default: twindragon_htwist_moe_matmat_imma<4u><<<dgrid, 128, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_expert_offsets, ctx->b_expert_counts, ctx->b_bucket_pairs, ctx->b_tile_expert, ctx->b_tile_tbase, ctx->d_num_tiles, ctx->b_topk_weights, ctx->b_h, dp); break;
                    }
                }
            } else {
                HTwistMoeDownParams dp {
                    moe.exp_down.rows, moe.exp_down.num_blocks, moe.exp_down.block_stride,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block,
                    moe.exp_down.data_stride, moe.exp_down.scale_stride, eff_top_k
                };
                dim3 dgrid((ctx->d + 3u) / 4u, batch, eff_top_k);
                switch (moe.exp_down.k_bits) {
                    case 1u: twindragon_htwist_moe_down_reduce<1u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 24u: twindragon_htwist_moe_down_reduce<24u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 60u: twindragon_htwist_moe_down_reduce<60u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 102u: twindragon_htwist_moe_down_reduce<102u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 103u: twindragon_htwist_moe_down_reduce<103u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 2u: twindragon_htwist_moe_down_reduce<2u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 3u: twindragon_htwist_moe_down_reduce<3u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    case 5u: twindragon_htwist_moe_down_reduce<5u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                    default: twindragon_htwist_moe_down_reduce<4u><<<dgrid, 64, 0, ctx->stream>>>(moe.exp_down.data, moe.exp_down.w_scales, mx4, ctx->b_moe_xsc, ctx->b_topk_ids, ctx->b_topk_weights, ctx->b_h, dp); break;
                }
            }

            if (moe.has_shared_expert) {
                if (!same_quant_bank_linear(moe.exp_gate, moe.shared_gate)) {
                    launch_quant_x(ctx, moe.shared_gate, ctx->b_xnorm, batch);
                }
                bool sh_up_shared = same_quant_input(moe.shared_gate, moe.shared_up);
                if (sh_up_shared) {
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_fork, ctx->stream));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream_aux1, ctx->ev_fork, 0));
                    launch_linear_only(ctx, moe.shared_gate, ctx->b_gate, 0u, batch, ctx->stream);
                    launch_linear_only(ctx, moe.shared_up, ctx->b_up, 0u, batch, ctx->stream_aux1);
                    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_join1, ctx->stream_aux1));
                    TWINDRAGON_CUDA_CHECK(cudaStreamWaitEvent(ctx->stream, ctx->ev_join1, 0));
                } else {
                    launch_linear_only(ctx, moe.shared_gate, ctx->b_gate, 0u, batch, ctx->stream);
                    launch_quant_x(ctx, moe.shared_up, ctx->b_xnorm, batch);
                    launch_linear_only(ctx, moe.shared_up, ctx->b_up, 0u, batch, ctx->stream);
                }
                RhtQuantParams swp {
                    moe.shared_down.cols, td_group_elems_from_gpb(moe.shared_down.groups_per_block),
                    moe.shared_down.num_groups, moe.shared_down.has_rht, ctx->act_qmax
                };
                twindragon_swiglu_rht64_quant_x<<<dim3((moe.shared_down.cols + 127u) / 128u, batch, 1), 128, 0, ctx->stream>>>(
                    ctx->b_gate, ctx->b_up,
                    moe.shared_down.has_rht ? moe.shared_down.rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
                    ctx->b_xq8, ctx->b_xsc, swp
                );
                if (!moe.has_shared_gate) {
                    launch_linear_only(ctx, moe.shared_down, ctx->b_h, 1u, batch, ctx->stream);
                } else {
                    launch_linear_only(ctx, moe.shared_down, ctx->b_shared_out, 0u, batch, ctx->stream);
                    SigmoidGateAddParams sgp { ctx->d };
                    twindragon_sigmoid_gate_add<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(
                        ctx->b_xnorm, moe.shared_expert_gate, ctx->b_shared_out, ctx->b_h, sgp
                    );
                }
            }
        }
        mark(8); // end MoE Down+Scatter
        if (prof_now) {
            cudaEventSynchronize(pe[8]);
            for (int k = 0; k < 8; ++k) {
                float dt = 0.0f;
                cudaEventElapsedTime(&dt, pe[k], pe[k + 1]);
                prof_ms[k] += double(dt);
            }
        }
    }
    if (prof_now) {
        for (int k = 0; k < 10; ++k) cudaEventDestroy(pe[k]);
        std::fprintf(stderr,
            "[PROFILE batch=%u start=%u nL=%u] QKV=%.2fms | QKRoPE=%.2fms | Attn=%.2fms | O=%.2fms | Router=%.2fms | MoE_GU=%.2fms | SwiQ=%.2fms | MoE_Dn=%.2fms | SUM=%.2fms\n",
            batch, start_pos, ctx->n_layers,
            prof_ms[0], prof_ms[1], prof_ms[2], prof_ms[3], prof_ms[4], prof_ms[5], prof_ms[6], prof_ms[7],
            prof_ms[0]+prof_ms[1]+prof_ms[2]+prof_ms[3]+prof_ms[4]+prof_ms[5]+prof_ms[6]+prof_ms[7]);
    }

    if (eff_layer_end < ctx->n_layers) {
        return;
    }

    if (verify_all != 0u && compute_argmax != 0u) {
        // Speculative verification: compute lm_head + parallel 2-stage argmax for ALL `batch` tokens
        launch_rmsnorm_quant(ctx, ctx->b_h, ctx->final_norm, ctx->lm_head, 0u, batch);
        launch_linear_only(ctx, ctx->lm_head, ctx->b_verify_logits, 0u, batch, ctx->stream);
        uint32_t* out_dst = argmax_out ? argmax_out : ctx->b_gen_tokens;
        twindragon_argmax_stage1_f32<<<dim3(TWINDRAGON_ARGMAX_PARTS, batch, 1), 256, 0, ctx->stream>>>(
            ctx->b_verify_logits, ctx->b_argmax_val, ctx->b_argmax_idx, ctx->vocab_size
        );
        twindragon_argmax_stage2_f32<<<dim3(1, batch, 1), 64, 0, ctx->stream>>>(
            ctx->b_argmax_val, ctx->b_argmax_idx, out_dst, TWINDRAGON_ARGMAX_PARTS
        );
    } else if (compute_logits != 0u) {
        if (is_slot_batch) {
            launch_rmsnorm_quant(ctx, ctx->b_h, ctx->final_norm, ctx->lm_head, 0u, batch);
            launch_linear_only(ctx, ctx->lm_head, ctx->b_logits_batch, 0u, batch, ctx->stream);
            if (compute_argmax != 0u) {
                twindragon_argmax_batched_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(
                    ctx->b_logits_batch, ctx->b_batch_argmax, ctx->vocab_size
                );
            }
        } else {
            const float* last_h = ctx->b_h + size_t(batch - 1u) * ctx->d;
            launch_rmsnorm_quant(ctx, last_h, ctx->final_norm, ctx->lm_head, 0u, 1u);
            launch_linear_only(ctx, ctx->lm_head, ctx->b_logits, 0u, 1u, ctx->stream);
            if (compute_argmax != 0u) {
                uint32_t* out_dst = argmax_out ? argmax_out : ctx->b_argmax;
                twindragon_argmax_stage1_f32<<<TWINDRAGON_ARGMAX_PARTS, 256, 0, ctx->stream>>>(
                    ctx->b_logits, ctx->b_argmax_val, ctx->b_argmax_idx, ctx->vocab_size
                );
                twindragon_argmax_stage2_f32<<<1, 64, 0, ctx->stream>>>(
                    ctx->b_argmax_val, ctx->b_argmax_idx, out_dst, TWINDRAGON_ARGMAX_PARTS
                );
            }
        }
    }
}

static cudaGraphExec_t get_or_capture_batch_decode_graph(
    TwindragonCudaCtx* ctx,
    uint32_t batch,
    uint32_t slot_stride,
    uint32_t max_pos
) {
    uint32_t gqa_mode = 0u;
    if (ctx->head_dim == 128u) {
        uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
        if (ctx->shared_prefix_len > 0u && ctx->kv_mode == 0u && gqa_group >= 1u && gqa_group <= 16u && ctx->b_batch_gqa_part_m) {
            gqa_mode = 64u + calc_cascade_prefix_splits(ctx, batch, ctx->shared_prefix_len);
        } else if (ctx->kv_mode == 0u && gqa_group >= 2u && gqa_group <= 16u && ctx->b_batch_gqa_part_m) {
            gqa_mode = 16u + calc_batch_gqa_splits(ctx, batch, max_pos);
        } else {
            gqa_mode = (batch < 16u && max_pos >= 128u) ? 4u : ((max_pos >= 64u) ? 3u : ((max_pos >= 16u) ? 2u : 1u));
        }
    }
    const uint64_t key =
        ((uint64_t(batch) << 36)
        | (uint64_t(slot_stride) << 8)
        | uint64_t(gqa_mode))
        ^ (uint64_t(ctx->shared_prefix_len) * 0x9E3779B97F4A7C15ULL);

    auto it = ctx->batch_decode_graphs.find(key);
    if (it != ctx->batch_decode_graphs.end()) {
        return it->second;
    }

    std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux1));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux2));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    TWINDRAGON_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeRelaxed));
    launch_batch_pass(
        ctx,
        ctx->d_batch_args,
        ctx->d_batch_args + batch,
        batch,
        max_pos,
        1u,
        1u,
        0u,
        ctx->d_batch_args + 2u * batch,
        slot_stride
    );
    TWINDRAGON_CUDA_CHECK(cudaStreamEndCapture(ctx->stream, &graph));
    TWINDRAGON_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    TWINDRAGON_CUDA_CHECK(cudaGraphDestroy(graph));
    ctx->batch_decode_graphs.emplace(key, exec);
    return exec;
}

static cudaGraphExec_t get_or_capture_decode_graph(
    TwindragonCudaCtx* ctx,
    uint32_t pos,
    uint32_t compute_logits,
    uint32_t compute_argmax
) {
    uint32_t gqa_mode = 0u;
    if (ctx->head_dim == 128u) {
        uint32_t ns = calc_splitk_splits(ctx, pos);
        if (ns > 1u) {
            gqa_mode = 16u + ns; // unique bucket per active split count (1..32)
        } else {
            gqa_mode = (pos >= 256u) ? 4u : ((pos >= 64u) ? 3u : ((pos >= 16u) ? 2u : 1u));
        }
    }
    const uint64_t key =
        (uint64_t(compute_logits ? 1u : 0u) << 12)
        | (uint64_t(compute_argmax ? 1u : 0u) << 8)
        | uint64_t(gqa_mode);

    auto it = ctx->decode_graphs.find(key);
    if (it != ctx->decode_graphs.end()) {
        return it->second;
    }

    // Ensure streams are idle & serialize capture against lazy cuBLAS module loads across threads
    std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux1));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux2));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    TWINDRAGON_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeRelaxed));
    launch_batch_pass(
        ctx,
        &ctx->d_step_args[0],
        &ctx->d_step_args[1],
        1u,
        pos,
        compute_logits,
        compute_argmax
    );
    TWINDRAGON_CUDA_CHECK(cudaStreamEndCapture(ctx->stream, &graph));
    TWINDRAGON_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    TWINDRAGON_CUDA_CHECK(cudaGraphDestroy(graph));
    ctx->decode_graphs.emplace(key, exec);
    return exec;
}

static cudaGraphExec_t get_or_capture_split_decode_graph(
    TwindragonCudaCtx* ctx,
    uint32_t pos,
    uint32_t eff_hook,
    bool upper_half
) {
    uint32_t gqa_mode = 0u;
    if (ctx->head_dim == 128u) {
        uint32_t ns = calc_splitk_splits(ctx, pos);
        if (ns > 1u) {
            gqa_mode = 16u + ns;
        } else {
            gqa_mode = (pos >= 256u) ? 4u : ((pos >= 64u) ? 3u : ((pos >= 16u) ? 2u : 1u));
        }
    }
    const uint64_t key =
        (uint64_t(upper_half ? 2u : 1u) << 32)
        | (uint64_t(eff_hook) << 16)
        | uint64_t(gqa_mode);

    auto it = ctx->decode_graphs.find(key);
    if (it != ctx->decode_graphs.end()) {
        return it->second;
    }

    std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux1));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream_aux2));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    RmsNormParams np { ctx->d, ctx->eps };
    TWINDRAGON_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeRelaxed));
    if (!upper_half) {
        launch_batch_pass(
            ctx,
            &ctx->d_step_args[0],
            &ctx->d_step_args[1],
            1u,
            pos,
            0u,
            0u,
            0u,
            nullptr,
            0u,
            false,
            nullptr,
            0u,
            0u,
            int32_t(eff_hook)
        );
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            ctx->b_h, ctx->layers[eff_hook].input_norm, ctx->b_xnorm, np
        );
    } else {
        launch_batch_pass(
            ctx,
            nullptr,
            &ctx->d_step_args[1],
            1u,
            pos,
            1u,
            0u,
            0u,
            nullptr,
            0u,
            false,
            nullptr,
            0u,
            eff_hook,
            int32_t(ctx->n_layers)
        );
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            ctx->b_h, ctx->final_norm, ctx->b_xnorm, np
        );
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamEndCapture(ctx->stream, &graph));
    TWINDRAGON_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    TWINDRAGON_CUDA_CHECK(cudaGraphDestroy(graph));
    ctx->decode_graphs.emplace(key, exec);
    return exec;
}

// =============================================================================
// Bit-Exact Power-of-Two Shift-Scale (`int64`) & Fixed-Order IEEE-754 Mode
// =============================================================================

struct DetMatvecPow2ParamsCuda {
    uint32_t rows, num_blocks, block_stride, num_groups, groups_per_block, add_residual;
    uint32_t expert_slot, data_stride, scale_stride;
};
struct DetRmsParamsCuda { uint32_t dim; float eps; };
struct DetRhtQuantParamsCuda {
    uint32_t cols, group_elems, num_groups, has_rht;
    float qmax;
    uint32_t signs_expert_slot;
};
struct DetQkRopeKvParamsCuda {
    uint32_t n_q_heads, n_kv_heads, head_dim, pos, has_q_norm, has_k_norm, q_norm_len, k_norm_len;
    float eps;
};
struct DetGqaParamsCuda { uint32_t n_q_heads, n_kv_heads, head_dim, pos; float inv_sqrt_hd; };
struct DetMoeRouterParamsCuda { uint32_t dim, num_experts, top_k, norm_topk_prob; };
struct DetAddScaledParamsCuda { uint32_t n, slot, zero_first; };

__device__ __forceinline__ float td_ceil_pow2_f32(float v) {
    if (v <= 1e-15f) return 0.0f;
    uint32_t bits = __float_as_uint(v);
    uint32_t mant = bits & 0x007FFFFFu;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if (mant != 0u) exp += 1u;
    if (exp >= 254u) exp = 254u;
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ float td_ldexp_i64_f32(int64_t acc, int32_t exp_v) {
    if (acc == 0) return 0.0f;
    float val = __ll2float_rn(acc);
    int32_t e = exp_v;
    while (e > 127) {
        val = __fmul_rn(val, __uint_as_float((127u + 127u) << 23));
        e -= 127;
    }
    while (e < -126) {
        val = __fmul_rn(val, __uint_as_float(1u << 23));
        e += 126;
    }
    return __fmul_rn(val, __uint_as_float(uint32_t(e + 127) << 23));
}

__device__ __forceinline__ float td_expf_det(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float kf = rintf(__fmul_rn(x, 1.4426950408889634f));
    int32_t n = __float2int_rn(kf);
    float r = __fsub_rn(x, __fmul_rn(kf, 0.693359375f));
    r = __fadd_rn(r, __fmul_rn(kf, 2.12194440e-4f));
    float p = 1.38888889e-3f;
    p = __fadd_rn(__fmul_rn(p, r), 8.33333333e-3f);
    p = __fadd_rn(__fmul_rn(p, r), 4.16666667e-2f);
    p = __fadd_rn(__fmul_rn(p, r), 1.66666667e-1f);
    p = __fadd_rn(__fmul_rn(p, r), 5.00000000e-1f);
    p = __fadd_rn(__fmul_rn(p, r), 1.0f);
    p = __fadd_rn(__fmul_rn(p, r), 1.0f);
    int32_t e = n;
    while (e > 127) {
        p = __fmul_rn(p, __uint_as_float((127u + 127u) << 23));
        e -= 127;
    }
    while (e < -126) {
        p = __fmul_rn(p, __uint_as_float(1u << 23));
        e += 126;
    }
    return __fmul_rn(p, __uint_as_float(uint32_t(e + 127) << 23));
}

__global__ void td_det_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    DetRmsParamsCuda p
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    float ss = 0.0f;
    for (uint32_t i = 0u; i < p.dim; ++i) {
        float v = x[i];
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(p.dim)), p.eps)));
    for (uint32_t i = 0u; i < p.dim; ++i) {
        out[i] = __fmul_rn(__fmul_rn(x[i], inv), w[i]);
    }
}

__global__ void td_det_rht64_quant_pow2(
    const float* __restrict__ x,
    const int8_t* __restrict__ signs,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_sc,
    const uint32_t* __restrict__ topk_ids,
    DetRhtQuantParamsCuda p
) {
    uint32_t tile = blockIdx.x;
    const uint32_t base128 = tile * 128u;
    if (threadIdx.x != 0u || base128 >= p.cols) return;
    size_t signs_off = (p.signs_expert_slot != 0xFFFFFFFFu)
        ? size_t(topk_ids[p.signs_expert_slot]) * size_t(p.cols)
        : 0;
    float buf[128];
    for (uint32_t i = 0u; i < 128u; ++i) buf[i] = (base128 + i < p.cols) ? x[base128 + i] : 0.0f;
    if (p.has_rht != 0u) {
        for (uint32_t off = 0u; off < 128u; off += 64u) {
            if (base128 + off >= p.cols) break;
            for (uint32_t i = 0u; i < 64u; ++i) {
                if (signs[signs_off + base128 + off + i] < 0) buf[off + i] = -buf[off + i];
            }
            for (uint32_t h = 1u; h < 64u; h <<= 1) {
                for (uint32_t i = 0u; i < 64u; i += (h << 1)) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        float a = buf[off + i + j];
                        float b = buf[off + i + j + h];
                        buf[off + i + j]     = __fadd_rn(a, b);
                        buf[off + i + j + h] = __fsub_rn(a, b);
                    }
                }
            }
            for (uint32_t i = 0u; i < 64u; ++i) buf[off + i] = __fmul_rn(buf[off + i], 0.125f);
        }
    }
    const uint32_t ge = p.group_elems;
    const uint32_t sub_groups = 128u / ge;
    for (uint32_t sg = 0u; sg < sub_groups; ++sg) {
        uint32_t g_off = sg * ge;
        uint32_t gid = tile * sub_groups + sg;
        if (gid >= p.num_groups) break;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < ge; ++i) {
            float av = fabsf(buf[g_off + i]);
            if (av > amax) amax = av;
        }
        float sc = td_ceil_pow2_f32(__fdiv_rn(amax, p.qmax));
        x_sc[gid] = sc;
        if (sc > 0.0f) {
            int32_t ex = int32_t((__float_as_uint(sc) >> 23) & 0xFFu) - 127;
            float inv_sc = __uint_as_float(uint32_t(127 - ex) << 23);
            for (uint32_t i = 0u; i < ge; ++i) {
                float q = clampf(rintf(__fmul_rn(buf[g_off + i], inv_sc)), -p.qmax, p.qmax);
                x_q[base128 + g_off + i] = static_cast<int8_t>(__float2int_rn(q));
            }
        } else {
            for (uint32_t i = 0u; i < ge; ++i) x_q[base128 + g_off + i] = 0;
        }
    }
}

template <uint32_t K_BITS>
__global__ void twindragon_det_matvec_pow2_i64(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ w_scales,
    const int32_t* __restrict__ x4,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    const uint32_t* __restrict__ topk_ids,
    DetMatvecPow2ParamsCuda p
) {
    __shared__ DecodePolyLutSmem<K_BITS> s_poly;
    if constexpr (K_BITS == 24u || K_BITS == 60u || K_BITS == 102u || K_BITS == 103u) {
        s_poly.load(threadIdx.x, 32u);
        __syncthreads();
    }
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= p.rows) return;

    size_t exp_data_off = 0;
    size_t exp_scale_off = 0;
    if (p.expert_slot != 0xFFFFFFFFu) {
        uint32_t eid = topk_ids[p.expert_slot];
        exp_data_off = size_t(eid) * size_t(p.data_stride);
        exp_scale_off = size_t(eid) * size_t(p.scale_stride);
    }

    const uint32_t nb = p.num_blocks;
    const uint32_t stride = p.block_stride;
    const uint32_t ng = p.num_groups;
    const uint8_t* row_ptr = data + exp_data_off + size_t(row) * nb * stride;
    const __half*  sc_row  = w_scales + exp_scale_off + size_t(row) * ng;

    __shared__ int32_t s_d[512];
    __shared__ int32_t s_e[512];
    __shared__ int64_t s_acc[32];

    const int32_t I32_MIN = (-2147483647 - 1);
    int32_t local_emax = I32_MIN;

    for (uint32_t g_idx = lane; g_idx < ng; g_idx += 32u) {
        float xs = x_scales[g_idx];
        float ws = __half2float(sc_row[g_idx]);
        if (xs <= 0.0f || ws <= 0.0f) {
            s_d[g_idx] = 0;
            s_e[g_idx] = I32_MIN;
            continue;
        }
        int32_t dg = 0;
        if (p.groups_per_block == 8u) {
            uint32_t b = g_idx >> 3;
            uint32_t sub = g_idx & 7u;
            const uint8_t* blk = row_ptr + size_t(b) * stride;
            const int32_t* xb = x4 + (b * 64u + sub * 8u);
            int32_t s0, s1;
            htwist_block_dot2<K_BITS>(blk, blk, xb, sub, s0, s1, s_poly.ptr());
            dg = s0;
        } else if (p.groups_per_block == 4u) {
            uint32_t b = g_idx >> 2;
            uint32_t h = g_idx & 3u;
            const uint8_t* blk = row_ptr + size_t(b) * stride;
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t sub = h * 2u + s;
                const int32_t* xb = x4 + (b * 64u + sub * 8u);
                int32_t s0, s1;
                htwist_block_dot2<K_BITS>(blk, blk, xb, sub, s0, s1, s_poly.ptr());
                dg += s0;
            }
        } else {
            uint32_t b = g_idx >> 1;
            uint32_t h = g_idx & 1u;
            const uint8_t* blk = row_ptr + size_t(b) * stride;
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t sub = h * 4u + s;
                const int32_t* xb = x4 + (b * 64u + sub * 8u);
                int32_t s0, s1;
                htwist_block_dot2<K_BITS>(blk, blk, xb, sub, s0, s1, s_poly.ptr());
                dg += s0;
            }
        }
        s_d[g_idx] = dg;
        if (dg != 0) {
            int32_t ew = int32_t((__float_as_uint(ws) >> 23) & 0xFFu) - 127;
            int32_t ex = int32_t((__float_as_uint(xs) >> 23) & 0xFFu) - 127;
            int32_t eg = ew + ex;
            s_e[g_idx] = eg;
            if (eg > local_emax) local_emax = eg;
        } else {
            s_e[g_idx] = I32_MIN;
        }
    }

    int32_t e_max = local_emax;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t other = __shfl_xor_sync(0xFFFFFFFFu, e_max, offset);
        if (other > e_max) e_max = other;
    }
    __syncthreads();

    if (e_max == I32_MIN) {
        if (lane == 0u && p.add_residual == 0u) out[row] = 0.0f;
        return;
    }

    int32_t e_base = e_max - 30;
    int64_t local_acc = 0;
    for (uint32_t g_idx = lane; g_idx < ng; g_idx += 32u) {
        int32_t dg = s_d[g_idx];
        int32_t eg = s_e[g_idx];
        if (dg == 0 || eg == I32_MIN) continue;
        int32_t sh = eg - e_base;
        if (sh >= 0) {
            local_acc += (int64_t(dg) << uint32_t(sh));
        } else {
            uint32_t rsh = uint32_t(-sh);
            if (rsh < 63u) {
                local_acc += (int64_t(dg) >> rsh);
            }
        }
    }
    s_acc[lane] = local_acc;
    __syncthreads();

    if (lane == 0u) {
        int64_t tot = 0;
        for (uint32_t i = 0u; i < 32u; ++i) tot += s_acc[i];
        float val = td_ldexp_i64_f32(tot, e_base);
        if (p.add_residual != 0u) {
            out[row] = __fadd_rn(out[row], val);
        } else {
            out[row] = val;
        }
    }
}

__global__ void td_det_qk_norm_rope_kv(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rcos,
    const float* __restrict__ rsin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    DetQkRopeKvParamsCuda p
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint32_t hd = p.head_dim;
    const uint32_t half_hd = hd >> 1;
    const uint32_t kvd = p.n_kv_heads * hd;
    const uint32_t qd  = p.n_q_heads * hd;
    if (p.has_k_norm != 0u) {
        if (p.k_norm_len == hd) {
            for (uint32_t h = 0u; h < p.n_kv_heads; ++h) {
                uint32_t base = h * hd;
                float ss = 0.0f;
                for (uint32_t j = 0u; j < hd; ++j) { float val = k[base + j]; ss = __fadd_rn(ss, __fmul_rn(val, val)); }
                float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(hd)), p.eps)));
                for (uint32_t j = 0u; j < hd; ++j) k[base + j] = __fmul_rn(__fmul_rn(k[base + j], inv), k_norm[j]);
            }
        } else {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < kvd; ++j) { float val = k[j]; ss = __fadd_rn(ss, __fmul_rn(val, val)); }
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(kvd)), p.eps)));
            for (uint32_t j = 0u; j < kvd; ++j) k[j] = __fmul_rn(__fmul_rn(k[j], inv), k_norm[j]);
        }
    }
    if (p.has_q_norm != 0u) {
        if (p.q_norm_len == hd) {
            for (uint32_t h = 0u; h < p.n_q_heads; ++h) {
                uint32_t base = h * hd;
                float ss = 0.0f;
                for (uint32_t j = 0u; j < hd; ++j) { float val = q[base + j]; ss = __fadd_rn(ss, __fmul_rn(val, val)); }
                float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(hd)), p.eps)));
                for (uint32_t j = 0u; j < hd; ++j) q[base + j] = __fmul_rn(__fmul_rn(q[base + j], inv), q_norm[j]);
            }
        } else {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < qd; ++j) { float val = q[j]; ss = __fadd_rn(ss, __fmul_rn(val, val)); }
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(qd)), p.eps)));
            for (uint32_t j = 0u; j < qd; ++j) q[j] = __fmul_rn(__fmul_rn(q[j], inv), q_norm[j]);
        }
    }
    const float* cos_p = rcos + size_t(p.pos) * half_hd;
    const float* sin_p = rsin + size_t(p.pos) * half_hd;
    for (uint32_t h = 0u; h < p.n_kv_heads; ++h) {
        uint32_t base = h * hd;
        for (uint32_t j = 0u; j < half_hd; ++j) {
            float x0 = k[base + j];
            float x1 = k[base + j + half_hd];
            float c = cos_p[j]; float s = sin_p[j];
            k[base + j]           = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            k[base + j + half_hd] = __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
        }
    }
    for (uint32_t h = 0u; h < p.n_q_heads; ++h) {
        uint32_t base = h * hd;
        for (uint32_t j = 0u; j < half_hd; ++j) {
            float x0 = q[base + j];
            float x1 = q[base + j + half_hd];
            float c = cos_p[j]; float s = sin_p[j];
            q[base + j]           = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            q[base + j + half_hd] = __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
        }
    }
    size_t off = size_t(p.pos) * kvd;
    for (uint32_t i = 0u; i < kvd; ++i) {
        k_cache[off + i] = __float2half_rn(k[i]);
        v_cache[off + i] = __float2half_rn(v[i]);
    }
}

__global__ void td_det_gqa_attn(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    DetGqaParamsCuda p
) {
    uint32_t head = blockIdx.x;
    if (threadIdx.x != 0u || head >= p.n_q_heads) return;
    const uint32_t hd = p.head_dim;
    const uint32_t kv_head = head / (p.n_q_heads / p.n_kv_heads);
    const uint32_t kvd = p.n_kv_heads * hd;
    const float* qh = q + head * hd;
    float scores[2048];
    float max_s = -INFINITY;
    for (uint32_t t = 0u; t <= p.pos; ++t) {
        const __half* ks = k_cache + size_t(t) * kvd + kv_head * hd;
        float s = 0.0f;
        for (uint32_t j = 0u; j < hd; ++j) s = __fadd_rn(s, __fmul_rn(qh[j], __half2float(ks[j])));
        s = __fmul_rn(s, p.inv_sqrt_hd);
        scores[t] = s;
        if (s > max_s) max_s = s;
    }
    float sum_exp = 0.0f;
    for (uint32_t t = 0u; t <= p.pos; ++t) {
        float e = td_expf_det(__fsub_rn(scores[t], max_s));
        scores[t] = e;
        sum_exp = __fadd_rn(sum_exp, e);
    }
    float inv_sum = __fdiv_rn(1.0f, sum_exp);
    float* dst = out + head * hd;
    for (uint32_t j = 0u; j < hd; ++j) dst[j] = 0.0f;
    for (uint32_t t = 0u; t <= p.pos; ++t) {
        float w = __fmul_rn(scores[t], inv_sum);
        const __half* vs = v_cache + size_t(t) * kvd + kv_head * hd;
        for (uint32_t j = 0u; j < hd; ++j) dst[j] = __fadd_rn(dst[j], __fmul_rn(w, __half2float(vs[j])));
    }
}

__global__ void td_det_silu_mul(
    float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, td_expf_det(-g)));
    gate[i] = __fmul_rn(__fmul_rn(g, sig), up[i]);
}

__global__ void td_det_moe_router(
    const float* __restrict__ x_norm,
    const float* __restrict__ router_gate,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    DetMoeRouterParamsCuda p
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    float rlogits[256];
    float rmax = -INFINITY;
    for (uint32_t e = 0u; e < p.num_experts; ++e) {
        const float* row = router_gate + size_t(e) * p.dim;
        float s = 0.0f;
        for (uint32_t j = 0u; j < p.dim; ++j) s = __fadd_rn(s, __fmul_rn(row[j], x_norm[j]));
        rlogits[e] = s;
        if (s > rmax) rmax = s;
    }
    float rsum = 0.0f;
    for (uint32_t e = 0u; e < p.num_experts; ++e) {
        float ex = td_expf_det(__fsub_rn(rlogits[e], rmax));
        rlogits[e] = ex;
        rsum = __fadd_rn(rsum, ex);
    }
    float inv_rsum = __fdiv_rn(1.0f, rsum);
    for (uint32_t e = 0u; e < p.num_experts; ++e) rlogits[e] = __fmul_rn(rlogits[e], inv_rsum);
    bool used[256];
    for (uint32_t e = 0u; e < p.num_experts; ++e) used[e] = false;
    float wsum = 0.0f;
    for (uint32_t k = 0u; k < p.top_k; ++k) {
        uint32_t best_i = 0u;
        float best_v = -1.0f;
        for (uint32_t e = 0u; e < p.num_experts; ++e) {
            if (!used[e] && rlogits[e] > best_v) {
                best_v = rlogits[e];
                best_i = e;
            }
        }
        used[best_i] = true;
        topk_ids[k] = best_i;
        topk_w[k] = best_v;
        wsum = __fadd_rn(wsum, best_v);
    }
    if (p.norm_topk_prob != 0u && wsum > 0.0f) {
        float inv_w = __fdiv_rn(1.0f, wsum);
        for (uint32_t k = 0u; k < p.top_k; ++k) topk_w[k] = __fmul_rn(topk_w[k], inv_w);
    }
}

__global__ void td_det_add_scaled(
    float* __restrict__ acc,
    const float* __restrict__ src,
    const float* __restrict__ weights,
    DetAddScaledParamsCuda p
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float w = (p.slot == 0xFFFFFFFFu) ? 1.0f : weights[p.slot];
    float base = (p.zero_first != 0u) ? 0.0f : acc[i];
    acc[i] = __fadd_rn(base, __fmul_rn(w, src[i]));
}

static void launch_det_quant_and_linear_cuda(
    TwindragonCudaCtx* ctx,
    const float* x_buf,
    const int8_t* rht_signs,
    uint32_t cols, uint32_t num_groups, uint32_t groups_per_block, uint32_t has_rht,
    const uint8_t* w_data, const __half* w_scales,
    uint32_t rows, uint32_t num_blocks, uint32_t block_stride, uint32_t k_bits,
    float* out_buf, uint32_t add_residual,
    uint32_t expert_slot, uint32_t data_stride, uint32_t scale_stride,
    uint32_t signs_expert_slot = 0xFFFFFFFFu
) {
    uint32_t ge = td_group_elems_from_gpb(groups_per_block);
    DetRhtQuantParamsCuda qp { cols, ge, num_groups, has_rht, ctx->act_qmax, signs_expert_slot };
    td_det_rht64_quant_pow2<<<(cols + 127u) / 128u, 1, 0, ctx->stream>>>(
        x_buf,
        rht_signs ? rht_signs : static_cast<const int8_t*>(ctx->dummy_buf),
        ctx->b_xq8,
        ctx->b_xsc,
        ctx->b_topk_ids ? ctx->b_topk_ids : static_cast<const uint32_t*>(ctx->dummy_buf),
        qp
    );
    DetMatvecPow2ParamsCuda mp {
        rows, num_blocks, block_stride, num_groups, groups_per_block, add_residual,
        expert_slot, data_stride, scale_stride
    };
    const int32_t* x4 = reinterpret_cast<const int32_t*>(ctx->b_xq8);
    const uint32_t* topk = ctx->b_topk_ids ? ctx->b_topk_ids : static_cast<const uint32_t*>(ctx->dummy_buf);
    switch (k_bits) {
        case 1u:  twindragon_det_matvec_pow2_i64<1u> <<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 2u:  twindragon_det_matvec_pow2_i64<2u> <<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 3u:  twindragon_det_matvec_pow2_i64<3u> <<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 5u:  twindragon_det_matvec_pow2_i64<5u> <<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 24u: twindragon_det_matvec_pow2_i64<24u><<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 60u: twindragon_det_matvec_pow2_i64<60u><<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 102u: twindragon_det_matvec_pow2_i64<102u><<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        case 103u: twindragon_det_matvec_pow2_i64<103u><<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
        default:  twindragon_det_matvec_pow2_i64<4u> <<<rows, 32, 0, ctx->stream>>>(w_data, w_scales, x4, ctx->b_xsc, out_buf, topk, mp); break;
    }
}

static void launch_single_token_det_cuda(
    TwindragonCudaCtx* ctx,
    uint32_t token_id,
    uint32_t pos,
    uint32_t compute_logits
) {
    const bool full_det = (ctx->det_mode >= 2u);
    ctx->h_step_args[0] = token_id;
    ctx->h_step_args[1] = pos;
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    if (ctx->embed_bf16) {
        twindragon_embed_bf16<<<dim3((ctx->d + 127u) / 128u, 1, 1), 128, 0, ctx->stream>>>(
            ctx->embed_bf16, ctx->b_h, ctx->d, &ctx->d_step_args[0]
        );
    } else {
        EmbedHTwistParams ep {
            ctx->d, ctx->lm_head.num_blocks, ctx->lm_head.block_stride,
            ctx->lm_head.num_groups, ctx->lm_head.groups_per_block, ctx->lm_head.k_bits
        };
        uint32_t chunks = ctx->d / 4u;
        twindragon_embed_htwist<<<dim3((chunks + 127u) / 128u, 1, 1), 128, 0, ctx->stream>>>(
            ctx->lm_head.data, ctx->lm_head.w_scales, ctx->b_h, ep, &ctx->d_step_args[0]
        );
    }

    auto do_rms = [&](const float* x_in, const float* w_norm, float* x_out) {
        if (full_det) {
            DetRmsParamsCuda rp { ctx->d, ctx->eps };
            td_det_rmsnorm<<<1, 1, 0, ctx->stream>>>(x_in, w_norm, x_out, rp);
        } else {
            RmsNormParams rp { ctx->d, ctx->eps };
            twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(x_in, w_norm, x_out, rp);
        }
    };

    auto do_lin = [&](const float* x_in, const CudaLinear& lin, float* y_out, uint32_t add_res) {
        launch_det_quant_and_linear_cuda(
            ctx, x_in, lin.rht_signs, lin.cols, lin.num_groups, lin.groups_per_block, lin.has_rht,
            lin.data, lin.w_scales, lin.rows, lin.num_blocks, lin.block_stride, lin.k_bits,
            y_out, add_res, 0xFFFFFFFFu, 0u, 0u
        );
    };

    const float inv_sqrt_hd = 1.0f / std::sqrt(float(ctx->head_dim));
    const uint32_t qd = ctx->n_q_heads * ctx->head_dim;
    const uint32_t kvd = ctx->n_kv_heads * ctx->head_dim;

    for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
        auto& ly = ctx->layers[l];
        do_rms(ctx->b_h, ly.input_norm, ctx->b_xnorm);
        do_lin(ctx->b_xnorm, ly.q_proj, ctx->b_q, 0u);
        do_lin(ctx->b_xnorm, ly.k_proj, ctx->b_k, 0u);
        do_lin(ctx->b_xnorm, ly.v_proj, ctx->b_v, 0u);

        if (ly.q_bias) twindragon_add_bias_f32<<<dim3((qd + 255u) / 256u, 1, 1), 256, 0, ctx->stream>>>(ctx->b_q, ly.q_bias, qd);
        if (ly.k_bias) twindragon_add_bias_f32<<<dim3((kvd + 255u) / 256u, 1, 1), 256, 0, ctx->stream>>>(ctx->b_k, ly.k_bias, kvd);
        if (ly.v_bias) twindragon_add_bias_f32<<<dim3((kvd + 255u) / 256u, 1, 1), 256, 0, ctx->stream>>>(ctx->b_v, ly.v_bias, kvd);

        if (full_det) {
            DetQkRopeKvParamsCuda qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos,
                ly.has_q_norm ? 1u : 0u, ly.has_k_norm ? 1u : 0u,
                ly.q_norm_len, ly.k_norm_len, ctx->eps
            };
            td_det_qk_norm_rope_kv<<<1, 1, 0, ctx->stream>>>(
                ctx->b_q, ctx->b_k, ctx->b_v, ly.q_norm, ly.k_norm,
                ctx->rope_cos, ctx->rope_sin, ly.k_cache, ly.v_cache, qkp
            );
            DetGqaParamsCuda gp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos, inv_sqrt_hd };
            td_det_gqa_attn<<<ctx->n_q_heads, 1, 0, ctx->stream>>>(
                ctx->b_q, ly.k_cache, ly.v_cache, ctx->b_attn, gp
            );
        } else {
            const bool q_full = (ly.q_norm_len > ctx->head_dim);
            const bool k_full = (ly.k_norm_len > ctx->head_dim);
            if (q_full) {
                RmsNormParams np { qd, ctx->eps };
                twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(ctx->b_q, ly.q_norm, ctx->b_q, np);
            }
            if (k_full) {
                RmsNormParams np { kvd, ctx->eps };
                twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(ctx->b_k, ly.k_norm, ctx->b_k, np);
            }
            QkRopeKvParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos,
                (ly.has_q_norm && !q_full) ? 1u : 0u, (ly.has_k_norm && !k_full) ? 1u : 0u, ctx->eps
            };
            twindragon_qk_norm_rope_kv_write<<<dim3(ctx->n_q_heads + ctx->n_kv_heads, 1, 1), 32, 0, ctx->stream>>>(
                ctx->b_q, ctx->b_k, ctx->b_v, ly.q_norm, ly.k_norm, ctx->rope_cos, ctx->rope_sin,
                ly.k_cache, ly.v_cache, &ctx->d_step_args[1], qkp
            );
            GqaAttnParams gp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos, inv_sqrt_hd };
            twindragon_gqa_attention_f16<<<dim3(ctx->n_q_heads, 1, 1), 32, 0, ctx->stream>>>(
                ctx->b_q, ly.k_cache, ly.v_cache, ctx->b_attn, &ctx->d_step_args[1], gp
            );
        }

        do_lin(ctx->b_attn, ly.o_proj, ctx->b_h, 1u);
        do_rms(ctx->b_h, ly.post_attn_norm, ctx->b_xnorm);

        if (!ly.is_moe) {
            do_lin(ctx->b_xnorm, ly.gate_proj, ctx->b_gate, 0u);
            do_lin(ctx->b_xnorm, ly.up_proj, ctx->b_up, 0u);
            td_det_silu_mul<<<(ctx->inter + 255u) / 256u, 256, 0, ctx->stream>>>(ctx->b_gate, ctx->b_up, ctx->inter);
            do_lin(ctx->b_gate, ly.down_proj, ctx->b_h, 1u);
        } else {
            auto& moe = ly.moe;
            DetMoeRouterParamsCuda mrp { ctx->d, moe.num_experts, moe.top_k, moe.norm_topk_prob };
            td_det_moe_router<<<1, 1, 0, ctx->stream>>>(
                ctx->b_xnorm, moe.router_gate, ctx->b_topk_ids, ctx->b_topk_weights, mrp
            );
            uint32_t mi = moe.moe_inter;
            for (uint32_t k = 0u; k < moe.top_k; ++k) {
                launch_det_quant_and_linear_cuda(
                    ctx, ctx->b_xnorm, moe.exp_gate.rht_signs, moe.exp_gate.cols,
                    moe.exp_gate.num_groups, moe.exp_gate.groups_per_block, moe.exp_gate.has_rht,
                    moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.rows,
                    moe.exp_gate.num_blocks, moe.exp_gate.block_stride, moe.exp_gate.k_bits,
                    ctx->b_moe_gate, 0u, k, moe.exp_gate.data_stride, moe.exp_gate.scale_stride
                );
                launch_det_quant_and_linear_cuda(
                    ctx, ctx->b_xnorm, moe.exp_up.rht_signs, moe.exp_up.cols,
                    moe.exp_up.num_groups, moe.exp_up.groups_per_block, moe.exp_up.has_rht,
                    moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.rows,
                    moe.exp_up.num_blocks, moe.exp_up.block_stride, moe.exp_up.k_bits,
                    ctx->b_moe_up, 0u, k, moe.exp_up.data_stride, moe.exp_up.scale_stride
                );
                td_det_silu_mul<<<(mi + 255u) / 256u, 256, 0, ctx->stream>>>(ctx->b_moe_gate, ctx->b_moe_up, mi);
                launch_det_quant_and_linear_cuda(
                    ctx, ctx->b_moe_gate, moe.exp_down.rht_signs, moe.exp_down.cols,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block, moe.exp_down.has_rht,
                    moe.exp_down.data, moe.exp_down.w_scales, moe.exp_down.rows,
                    moe.exp_down.num_blocks, moe.exp_down.block_stride, moe.exp_down.k_bits,
                    ctx->b_moe_down, 0u, k, moe.exp_down.data_stride, moe.exp_down.scale_stride, k
                );
                DetAddScaledParamsCuda asp { ctx->d, k, (k == 0u) ? 1u : 0u };
                td_det_add_scaled<<<(ctx->d + 255u) / 256u, 256, 0, ctx->stream>>>(
                    ctx->b_attn, ctx->b_moe_down, ctx->b_topk_weights, asp
                );
            }
            DetAddScaledParamsCuda fin_p { ctx->d, 0xFFFFFFFFu, 0u };
            td_det_add_scaled<<<(ctx->d + 255u) / 256u, 256, 0, ctx->stream>>>(
                ctx->b_h, ctx->b_attn, static_cast<const float*>(ctx->dummy_buf), fin_p
            );
        }
    }

    do_rms(ctx->b_h, ctx->final_norm, ctx->b_xnorm);
    if (compute_logits != 0u) {
        do_lin(ctx->b_xnorm, ctx->lm_head, ctx->b_logits, 0u);
    }
}

// =============================================================================
// C FFI Entry Points
// =============================================================================

extern "C" {

void twindragon_cuda_set_det_mode(void* ptr, uint32_t mode) {
    if (ptr) {
        static_cast<TwindragonCudaCtx*>(ptr)->det_mode = mode;
    }
}

void* twindragon_cuda_create(
    uint32_t d,
    uint32_t inter,
    uint32_t n_layers,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t vocab_size,
    uint32_t max_seq,
    float eps,
    const float* final_norm,
    const float* rope_cos,
    const float* rope_sin,
    const uint16_t* embed_bf16
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return nullptr;
    }
    TWINDRAGON_CUDA_CHECK(cudaSetDevice(0));

    auto* ctx = new TwindragonCudaCtx();
    TWINDRAGON_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    TWINDRAGON_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->stream_aux1, cudaStreamNonBlocking));
    TWINDRAGON_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->stream_aux2, cudaStreamNonBlocking));
    TWINDRAGON_CUDA_CHECK(cudaEventCreate(&ctx->ev_start));
    TWINDRAGON_CUDA_CHECK(cudaEventCreate(&ctx->ev_end));
    TWINDRAGON_CUDA_CHECK(cudaEventCreateWithFlags(&ctx->ev_fork, cudaEventDisableTiming));
    TWINDRAGON_CUDA_CHECK(cudaEventCreateWithFlags(&ctx->ev_join1, cudaEventDisableTiming));
    TWINDRAGON_CUDA_CHECK(cudaEventCreateWithFlags(&ctx->ev_join2, cudaEventDisableTiming));
    {
        std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
        if (cublasCreate(&ctx->cublas) == CUBLAS_STATUS_SUCCESS) {
            cublasSetStream(ctx->cublas, ctx->stream);
        } else {
            ctx->cublas = nullptr;
        }
    }
    ctx->d_step_args = cuda_alloc_copy<uint32_t>(nullptr, 2u * sizeof(uint32_t));
    TWINDRAGON_CUDA_CHECK(cudaMallocHost(&ctx->h_step_args, 2u * sizeof(uint32_t)));
    TWINDRAGON_CUDA_CHECK(cudaMallocHost(&ctx->h_argmax, sizeof(uint32_t)));

    ctx->d = d;
    ctx->inter = inter;
    ctx->n_layers = n_layers;
    ctx->n_q_heads = n_q_heads;
    ctx->n_kv_heads = n_kv_heads;
    ctx->head_dim = head_dim;
    ctx->vocab_size = vocab_size;
    ctx->max_seq = max_seq;
    ctx->kv_cap = (max_seq < 2048u) ? (max_seq > 0u ? max_seq : 1u) : 2048u;
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    uint32_t target_bm = (total_vram >= (100ULL << 30))
        ? 2560u
        : ((total_vram >= (38ULL << 30))
            ? ((inter <= 8192u) ? 2560u : 1024u)
            : ((total_vram >= (20ULL << 30))
                ? ((inter <= 8192u) ? 512u : 256u)
                : ((inter <= 4096u) ? 256u : 128u)));
    if (max_seq > 0u && target_bm > max_seq) target_bm = max_seq;
    if (target_bm == 0u) target_bm = 1u;
    ctx->batch_max = target_bm;
    ctx->kv_mode = 0u;
    ctx->eps = eps;
    ctx->act_qmax = 127.0f;
    ctx->moe_top_p = 1.0f;
    ctx->moe_min_k = 0u;
    ctx->moe_top_k_override = 0u;
    ctx->moe_spec_budget = 0u;
    ctx->moe_matmat_min_batch = 4u;

    ctx->dummy_buf  = cuda_alloc_copy<void>(nullptr, 64);
    ctx->final_norm = cuda_alloc_copy<float>(final_norm, size_t(d) * sizeof(float));
    ctx->rope_cos   = cuda_alloc_copy<float>(rope_cos, size_t(max_seq) * (head_dim / 2) * sizeof(float));
    ctx->rope_sin   = cuda_alloc_copy<float>(rope_sin, size_t(max_seq) * (head_dim / 2) * sizeof(float));
    ctx->embed_bf16 = embed_bf16 ? cuda_alloc_copy<uint16_t>(embed_bf16, size_t(vocab_size) * d * sizeof(uint16_t)) : nullptr;

    uint32_t max_col = d > inter ? d : inter;
    uint32_t q_dim = n_q_heads * head_dim;
    if (q_dim > max_col) max_col = q_dim;
    uint32_t kv_dim = n_kv_heads * head_dim;

    const size_t bm = ctx->batch_max;
    ctx->d_tok_ids    = cuda_alloc_copy<uint32_t>(nullptr, bm * sizeof(uint32_t));
    ctx->b_h          = cuda_alloc_copy<float>(nullptr, bm * d * sizeof(float));
    ctx->b_xnorm      = cuda_alloc_copy<float>(nullptr, bm * d * sizeof(float));
    ctx->b_xq8        = cuda_alloc_copy<int8_t>(nullptr, bm * max_col * sizeof(int8_t));
    ctx->b_xsc        = cuda_alloc_copy<float>(nullptr, bm * (max_col / 32u) * sizeof(float));
    ctx->b_q          = cuda_alloc_copy<float>(nullptr, bm * q_dim * sizeof(float));
    ctx->b_k          = cuda_alloc_copy<float>(nullptr, bm * kv_dim * sizeof(float));
    ctx->b_v          = cuda_alloc_copy<float>(nullptr, bm * kv_dim * sizeof(float));
    ctx->b_attn       = cuda_alloc_copy<float>(nullptr, bm * q_dim * sizeof(float));
    ctx->b_gate       = cuda_alloc_copy<float>(nullptr, bm * inter * sizeof(float));
    ctx->b_up         = cuda_alloc_copy<float>(nullptr, bm * inter * sizeof(float));
    ctx->b_logits          = cuda_alloc_copy<float>(nullptr, size_t(vocab_size) * sizeof(float));
    ctx->verify_logits_cap = 0;
    ctx->b_verify_logits   = nullptr;
    ctx->b_argmax_val      = cuda_alloc_copy<float>(nullptr, 16u * TWINDRAGON_ARGMAX_PARTS * sizeof(float));
    ctx->b_argmax_idx      = cuda_alloc_copy<uint32_t>(nullptr, 16u * TWINDRAGON_ARGMAX_PARTS * sizeof(uint32_t));
    ctx->b_argmax          = cuda_alloc_copy<uint32_t>(nullptr, 16);
    ctx->gen_tokens_cap    = 256u;
    ctx->b_gen_tokens      = cuda_alloc_copy<uint32_t>(nullptr, ctx->gen_tokens_cap * sizeof(uint32_t));
    ctx->b_gqa_part_m      = cuda_alloc_copy<float>(nullptr, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * sizeof(float));
    ctx->b_gqa_part_l      = cuda_alloc_copy<float>(nullptr, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * sizeof(float));
    ctx->b_gqa_part_o      = cuda_alloc_copy<float4>(nullptr, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * 32u * sizeof(float4));

    ctx->layers.resize(n_layers);
    const size_t init_kv_bytes = size_t(ctx->kv_cap) * kv_dim * sizeof(__half);
    for (uint32_t l = 0; l < n_layers; ++l) {
        ctx->layers[l].k_cache = cuda_alloc_copy<__half>(nullptr, init_kv_bytes);
        ctx->layers[l].v_cache = cuda_alloc_copy<__half>(nullptr, init_kv_bytes);
        ctx->layers[l].k_scales = nullptr;
        ctx->layers[l].v_scales = nullptr;
        TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].k_cache, 0, init_kv_bytes));
        TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].v_cache, 0, init_kv_bytes));
    }
    return ctx;
}

// Opt-in KV cache quantization mode: 0 = F16 (default lossless), 1 = RHT-I8, 2 = RHT-Q4 (requires head_dim == 128).
uint32_t twindragon_cuda_set_kv_mode(void* ptr, uint32_t kv_mode) {
    if (!ptr) return 0u;
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    uint32_t desired = (kv_mode <= 2u && ctx->head_dim == 128u) ? kv_mode : 0u;
    if (desired == ctx->kv_mode) return ctx->kv_mode;
    invalidate_decode_graphs(ctx);
    if (ctx->stream) TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    ctx->kv_mode = desired;
    const size_t bytes = size_t(ctx->kv_cap) * kv_token_bytes(ctx);
    const size_t sc_bytes = size_t(ctx->kv_cap) * kv_scale_token_bytes(ctx);
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        if (ctx->layers[l].k_cache) cudaFree(ctx->layers[l].k_cache);
        if (ctx->layers[l].v_cache) cudaFree(ctx->layers[l].v_cache);
        if (ctx->layers[l].k_scales) cudaFree(ctx->layers[l].k_scales);
        if (ctx->layers[l].v_scales) cudaFree(ctx->layers[l].v_scales);
        ctx->layers[l].k_cache = cuda_alloc_copy<__half>(nullptr, bytes);
        ctx->layers[l].v_cache = cuda_alloc_copy<__half>(nullptr, bytes);
        TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].k_cache, 0, bytes));
        TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].v_cache, 0, bytes));
        if (sc_bytes > 0u) {
            ctx->layers[l].k_scales = cuda_alloc_copy<__half>(nullptr, sc_bytes);
            ctx->layers[l].v_scales = cuda_alloc_copy<__half>(nullptr, sc_bytes);
            TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].k_scales, 0, sc_bytes));
            TWINDRAGON_CUDA_CHECK(cudaMemset(ctx->layers[l].v_scales, 0, sc_bytes));
        } else {
            ctx->layers[l].k_scales = nullptr;
            ctx->layers[l].v_scales = nullptr;
        }
    }
    return ctx->kv_mode;
}

uint32_t twindragon_cuda_kv_mode(void* ptr) {
    if (!ptr) return 0u;
    return static_cast<TwindragonCudaCtx*>(ptr)->kv_mode;
}

// Opt-in dynamic Top-P / adaptive Top-K MoE routing & draft top_k override.
// Default: top_p = 1.0f, min_k = 0, top_k_override = 0 (strictly lossless static top_k).
void twindragon_cuda_set_moe_routing(void* ptr, float top_p, uint32_t min_k, uint32_t top_k_override) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    float clamped_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    if (ctx->moe_top_p != clamped_p || ctx->moe_min_k != min_k || ctx->moe_top_k_override != top_k_override) {
        invalidate_decode_graphs(ctx);
        ctx->moe_top_p = clamped_p;
        ctx->moe_min_k = min_k;
        ctx->moe_top_k_override = top_k_override;
    }
}

void twindragon_cuda_set_moe_spec_config(void* ptr, uint32_t expert_budget, uint32_t matmat_min_batch) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ctx->moe_spec_budget = expert_budget;
    if (matmat_min_batch >= 2u) {
        ctx->moe_matmat_min_batch = matmat_min_batch;
    }
}

void twindragon_cuda_set_shared_prefix(void* ptr, uint32_t prefix_len) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx) return;
    if (ctx->shared_prefix_len != prefix_len) {
        ctx->shared_prefix_len = prefix_len;
        invalidate_decode_graphs(ctx);
    }
}

void twindragon_cuda_set_act_qmax(void* ptr, float qmax) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    float clamped = (qmax >= 1.0f && qmax <= 127.0f) ? qmax : 127.0f;
    if (ctx->act_qmax != clamped) {
        invalidate_decode_graphs(ctx);
        ctx->act_qmax = clamped;
    }
}

uint32_t twindragon_cuda_kv_cap(void* ptr) {
    if (!ptr) return 0u;
    return static_cast<TwindragonCudaCtx*>(ptr)->kv_cap;
}

void twindragon_cuda_set_qkv_bias(
    void* ptr, uint32_t l,
    const float* q_bias, uint32_t q_len,
    const float* k_bias, uint32_t k_len,
    const float* v_bias, uint32_t v_len
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    auto& layer = ctx->layers[l];
    layer.q_bias = (q_bias && q_len > 0u) ? cuda_alloc_copy<float>(q_bias, size_t(q_len) * sizeof(float)) : nullptr;
    layer.k_bias = (k_bias && k_len > 0u) ? cuda_alloc_copy<float>(k_bias, size_t(k_len) * sizeof(float)) : nullptr;
    layer.v_bias = (v_bias && v_len > 0u) ? cuda_alloc_copy<float>(v_bias, size_t(v_len) * sizeof(float)) : nullptr;
    ctx->host_uploads_dirty = true;
}

void twindragon_cuda_set_layer_norms(
    void* ptr, uint32_t l,
    const float* input_norm, const float* post_attn_norm,
    const float* q_norm, uint32_t q_norm_len,
    const float* k_norm, uint32_t k_norm_len
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    auto& layer = ctx->layers[l];
    layer.input_norm = cuda_alloc_copy<float>(input_norm, size_t(ctx->d) * sizeof(float));
    layer.post_attn_norm = cuda_alloc_copy<float>(post_attn_norm, size_t(ctx->d) * sizeof(float));
    layer.q_norm_len = q_norm ? q_norm_len : 0u;
    layer.k_norm_len = k_norm ? k_norm_len : 0u;
    layer.has_q_norm = (layer.q_norm_len > 0u);
    layer.has_k_norm = (layer.k_norm_len > 0u);
    layer.q_norm = layer.has_q_norm ? cuda_alloc_copy<float>(q_norm, size_t(layer.q_norm_len) * sizeof(float)) : static_cast<float*>(ctx->dummy_buf);
    layer.k_norm = layer.has_k_norm ? cuda_alloc_copy<float>(k_norm, size_t(layer.k_norm_len) * sizeof(float)) : static_cast<float*>(ctx->dummy_buf);
    ctx->host_uploads_dirty = true;
}

void twindragon_cuda_set_linear(
    void* ptr, uint32_t l, uint32_t proj_id,
    const uint8_t* data, size_t data_len,
    const uint16_t* scales_f16, size_t scales_len,
    const int8_t* signs, uint32_t has_rht,
    uint32_t rows, uint32_t cols,
    uint32_t num_blocks, uint32_t block_stride,
    uint32_t num_groups, uint32_t groups_per_block,
    uint32_t k_bits
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    CudaLinear m{};
    m.data = cuda_alloc_copy<uint8_t>(data, data_len);
    m.w_scales = cuda_alloc_copy<__half>(scales_f16, scales_len * sizeof(uint16_t));
    m.rht_signs = has_rht ? cuda_alloc_copy<int8_t>(signs, cols) : nullptr;
    m.rows = rows; m.cols = cols;
    m.num_blocks = num_blocks; m.block_stride = block_stride;
    m.num_groups = num_groups; m.groups_per_block = groups_per_block;
    m.k_bits = k_bits; m.has_rht = has_rht;
    m.signs_hash = (has_rht && signs) ? hash_signs(signs, cols) : 14695981039346656037ULL;

    ctx->host_uploads_dirty = true;
    if (proj_id == 7u) { ctx->lm_head = m; return; }
    auto& layer = ctx->layers[l];
    switch (proj_id) {
        case 0: layer.q_proj = m; break;
        case 1: layer.k_proj = m; break;
        case 2: layer.v_proj = m; break;
        case 3: layer.o_proj = m; break;
        case 4: layer.gate_proj = m; break;
        case 5: layer.up_proj = m; break;
        case 6: layer.down_proj = m; break;
        case 8:  layer.moe.has_shared_expert = true; layer.moe.shared_gate = m; break;
        case 9:  layer.moe.has_shared_expert = true; layer.moe.shared_up   = m; break;
        case 10: layer.moe.has_shared_expert = true; layer.moe.shared_down = m; break;
    }
}

void twindragon_cuda_set_moe_router(
    void* ptr, uint32_t l,
    const float* router_gate,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t moe_inter,
    uint32_t norm_topk_prob,
    const float* shared_expert_gate
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    auto& layer = ctx->layers[l];
    layer.is_moe = true;
    auto& moe = layer.moe;
    size_t r_elems = size_t(num_experts) * size_t(ctx->d);
    moe.router_gate = cuda_alloc_copy<float>(router_gate, r_elems * sizeof(float));
    moe.router_gate_f16 = cuda_alloc_copy<__half>(nullptr, r_elems * sizeof(__half));
    // Launch on stream 0 so FP32->FP16 conversion is strictly ordered after stream-0 cudaMemcpy(router_gate).
    twindragon_f32_to_f16<<<uint32_t((r_elems + 255u) / 256u), 256, 0, 0>>>(moe.router_gate, moe.router_gate_f16, r_elems);
    ctx->host_uploads_dirty = true;
    moe.num_experts = num_experts;
    moe.top_k = top_k;
    moe.moe_inter = moe_inter;
    moe.norm_topk_prob = norm_topk_prob;
    moe.has_shared_gate = (shared_expert_gate != nullptr);
    moe.shared_expert_gate = shared_expert_gate ? cuda_alloc_copy<float>(shared_expert_gate, size_t(ctx->d) * sizeof(float)) : nullptr;
    ensure_moe_scratch(ctx, top_k, moe_inter, moe.has_shared_gate);
}

void twindragon_cuda_set_moe_experts(
    void* ptr, uint32_t l, uint32_t bank_id,
    const uint8_t* data, size_t data_len,
    const uint16_t* scales_f16, size_t scales_len,
    const int8_t* signs, size_t signs_len, uint32_t has_rht,
    uint32_t rows, uint32_t cols,
    uint32_t num_blocks, uint32_t block_stride,
    uint32_t num_groups, uint32_t groups_per_block,
    uint32_t k_bits,
    uint32_t data_stride, uint32_t scale_stride
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    CudaExpertBank b{};
    b.data = cuda_alloc_copy<uint8_t>(data, data_len);
    b.w_scales = cuda_alloc_copy<__half>(scales_f16, scales_len * sizeof(uint16_t));
    b.rht_signs = (has_rht && signs && signs_len > 0) ? cuda_alloc_copy<int8_t>(signs, signs_len) : nullptr;
    b.rows = rows; b.cols = cols;
    b.num_blocks = num_blocks; b.block_stride = block_stride;
    b.num_groups = num_groups; b.groups_per_block = groups_per_block;
    b.k_bits = k_bits; b.has_rht = has_rht;
    b.data_stride = data_stride; b.scale_stride = scale_stride;
    b.signs_hash = (has_rht && signs && signs_len >= cols) ? hash_signs(signs, cols) : 14695981039346656037ULL;

    auto& moe = ctx->layers[l].moe;
    ctx->host_uploads_dirty = true;
    switch (bank_id) {
        case 0: moe.exp_gate = b; break;
        case 1: moe.exp_up   = b; break;
        case 2: moe.exp_down = b; break;
    }
}

void twindragon_cuda_step(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    uint32_t compute_logits,
    float* out_logits,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ensure_kv_capacity(ctx, pos + 1u);
    if (ctx->det_mode > 0u) {
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        launch_single_token_det_cuda(ctx, token_id, pos, compute_logits);
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
        if (compute_logits != 0u && out_logits != nullptr) {
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
        }
        TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        if (out_gpu_ms) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
            *out_gpu_ms = double(ms);
        }
        return;
    }
    cudaGraphExec_t exec = get_or_capture_decode_graph(ctx, pos, compute_logits, 0u);
    ctx->h_step_args[0] = token_id;
    ctx->h_step_args[1] = pos;
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    if (compute_logits != 0u && out_logits != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

uint32_t twindragon_cuda_step_greedy(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ensure_kv_capacity(ctx, pos + 1u);
    cudaGraphExec_t exec = get_or_capture_decode_graph(ctx, pos, 1u, 1u);
    ctx->h_step_args[0] = token_id;
    ctx->h_step_args[1] = pos;
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->h_argmax, ctx->b_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
    return ctx->h_argmax[0];
}

// GPU-chained multi-step greedy decode: chains `n_steps` decode passes directly on GPU via
// `b_gen_tokens` with zero per-token host sync (single cudaStreamSynchronize + single D2H copy).
void twindragon_cuda_step_greedy_n(
    void* ptr,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t* out_tokens,
    double* out_gpu_ms
) {
    if (!ptr || n_steps == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ensure_kv_capacity(ctx, start_pos + n_steps);
    if (size_t(n_steps) + 1u > ctx->gen_tokens_cap) {
        size_t new_cap = (ctx->gen_tokens_cap > 0u) ? ctx->gen_tokens_cap : 256u;
        while (new_cap < size_t(n_steps) + 1u) new_cap *= 2u;
        if (ctx->b_gen_tokens) {
            TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            cudaFree(ctx->b_gen_tokens);
        }
        ctx->gen_tokens_cap = new_cap;
        ctx->b_gen_tokens = cuda_alloc_copy<uint32_t>(nullptr, new_cap * sizeof(uint32_t));
    }
    static const bool do_prof_dec = (std::getenv("TWINDRAGON_CUDA_PROFILE_DECODE") != nullptr);
    static uint32_t prof_dec_calls = 0u;
    if (do_prof_dec) ++prof_dec_calls;
    if (do_prof_dec && prof_dec_calls == 2u) {
        ctx->h_step_args[0] = first_token;
        ctx->h_step_args[1] = start_pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        cudaEvent_t ev_tot0, ev_tot1;
        cudaEventCreate(&ev_tot0); cudaEventCreate(&ev_tot1);
        cudaEventRecord(ev_tot0, ctx->stream);
        launch_batch_pass(
            ctx, &ctx->d_step_args[0], &ctx->d_step_args[1],
            1u, start_pos, 1u, 1u, 0u, nullptr, 0u, true, ctx->b_gen_tokens, 0u
        );
        cudaEventRecord(ev_tot1, ctx->stream);
        TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        float tot_ms = 0.0f; cudaEventElapsedTime(&tot_ms, ev_tot0, ev_tot1);
        cudaEventDestroy(ev_tot0); cudaEventDestroy(ev_tot1);
        std::fprintf(stderr, "[PROFILE_DECODE total_with_LMHead pos=%u] %.2fms\n", start_pos, tot_ms);
    }

    // Pre-capture all required single-token CUDA graphs BEFORE timing so graph capture never pollutes decode ms!
    std::vector<cudaGraphExec_t> execs(n_steps);
    for (uint32_t idx = 0u; idx < n_steps; ++idx) {
        execs[idx] = get_or_capture_decode_graph(ctx, start_pos + idx, 1u, 1u);
    }

    ctx->h_step_args[0] = first_token;
    ctx->h_step_args[1] = start_pos;
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
        ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t),
        cudaMemcpyHostToDevice, ctx->stream
    ));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t idx = 0u; idx < n_steps; ++idx) {
        TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(execs[idx], ctx->stream));
        twindragon_chain_step_args<<<1, 1, 0, ctx->stream>>>(
            ctx->d_step_args, ctx->b_argmax, ctx->b_gen_tokens + idx
        );
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    if (out_tokens) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_tokens, ctx->b_gen_tokens, size_t(n_steps) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

// Parallel speculative verification pass: runs `count` (1..16) tokens in ONE batched pass,
// overwrites KV[start_pos .. start_pos + count - 1] with exact K/V, and writes greedy argmax
// next-token predictions for ALL `count` positions into `out_argmax[0..count-1]`.
void twindragon_cuda_verify_greedy(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    uint32_t* out_argmax,
    double* out_gpu_ms
) {
    if (!ptr || count == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (count > 16u) count = 16u;
    if (count > ctx->batch_max) count = ctx->batch_max;
    ensure_kv_capacity(ctx, start_pos + count);
    size_t need_logits = size_t(count) * size_t(ctx->vocab_size);
    if (need_logits > ctx->verify_logits_cap) {
        if (ctx->b_verify_logits) {
            TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            cudaFree(ctx->b_verify_logits);
        }
        ctx->verify_logits_cap = need_logits;
        ctx->b_verify_logits = cuda_alloc_copy<float>(nullptr, need_logits * sizeof(float));
    }
    if (size_t(count) > ctx->gen_tokens_cap) {
        if (ctx->b_gen_tokens) {
            TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            cudaFree(ctx->b_gen_tokens);
        }
        ctx->gen_tokens_cap = count;
        ctx->b_gen_tokens = cuda_alloc_copy<uint32_t>(nullptr, size_t(count) * sizeof(uint32_t));
    }
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
        ctx->d_tok_ids, tokens, size_t(count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice, ctx->stream
    ));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    launch_batch_pass(
        ctx,
        ctx->d_tok_ids,
        nullptr,
        count,
        start_pos,
        1u,
        1u,
        0u,
        nullptr,
        0u,
        false,
        ctx->b_gen_tokens,
        1u
    );
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    if (out_argmax) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_argmax, ctx->b_gen_tokens, size_t(count) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_prefill(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    float* out_logits,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (count == 0u) { if (out_gpu_ms) *out_gpu_ms = 0.0; return; }
    ensure_kv_capacity(ctx, start_pos + count);
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
        uint32_t chunk = (count - offset > ctx->batch_max) ? ctx->batch_max : (count - offset);
        uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
        launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, start_pos + offset, is_last, 0u);
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    if (out_logits != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

uint32_t twindragon_cuda_prefill_greedy(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (count == 0u) { if (out_gpu_ms) *out_gpu_ms = 0.0; return 0u; }
    ensure_kv_capacity(ctx, start_pos + count);
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
        uint32_t chunk = (count - offset > ctx->batch_max) ? ctx->batch_max : (count - offset);
        uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
        launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, start_pos + offset, is_last, is_last);
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->h_argmax, ctx->b_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
    return ctx->h_argmax[0];
}

uint32_t twindragon_cuda_prefill_slot_greedy(
    void* ptr,
    uint32_t slot,
    uint32_t slot_stride,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (count == 0u) { if (out_gpu_ms) *out_gpu_ms = 0.0; return 0u; }
    uint32_t kv_off = slot * slot_stride;
    uint32_t kv_needed = kv_off + start_pos + count;
    if (kv_needed < (slot + 1u) * slot_stride) kv_needed = (slot + 1u) * slot_stride;
    ensure_kv_capacity_raw(ctx, kv_needed);
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
        uint32_t chunk = (count - offset > ctx->batch_max) ? ctx->batch_max : (count - offset);
        uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
        launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, start_pos + offset, is_last, is_last, kv_off, nullptr, 0u);
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->h_argmax, ctx->b_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
    return ctx->h_argmax[0];
}

void twindragon_cuda_step_batch_greedy(
    void* ptr,
    uint32_t batch,
    uint32_t slot_stride,
    const uint32_t* slots,
    const uint32_t* tokens,
    const uint32_t* positions,
    uint32_t* out_next_tokens,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (batch == 0u) { if (out_gpu_ms) *out_gpu_ms = 0.0; return; }
    uint32_t max_pos = 0u;
    uint32_t max_kv_needed = 0u;
    const uint32_t sp = ctx->shared_prefix_len;
    for (uint32_t i = 0u; i < batch; ++i) {
        if (positions[i] > max_pos) max_pos = positions[i];
        uint32_t need = (sp > 0u && positions[i] >= sp)
            ? (sp + slots[i] * slot_stride + (positions[i] - sp) + 1u)
            : (slots[i] * slot_stride + positions[i] + 1u);
        if (need > max_kv_needed) max_kv_needed = need;
    }
    ensure_kv_capacity_raw(ctx, max_kv_needed);
    ensure_batch_decode_scratch(ctx, batch);

    static const bool do_prof_b = (std::getenv("TWINDRAGON_CUDA_PROFILE_BATCH") != nullptr);
    static std::unordered_map<uint64_t, uint32_t> prof_b_seen;
    const uint64_t prof_b_key = (uint64_t(batch) << 20) | (uint64_t(sp) << 2) | ((max_pos >= 512u) ? 1u : 0u);
    if (do_prof_b && prof_b_seen[prof_b_key] == 1u) {
        prof_b_seen[prof_b_key] = 2u;
        std::memcpy(ctx->h_batch_args,              tokens,    size_t(batch) * sizeof(uint32_t));
        std::memcpy(ctx->h_batch_args + batch,      positions, size_t(batch) * sizeof(uint32_t));
        std::memcpy(ctx->h_batch_args + 2u * batch, slots,     size_t(batch) * sizeof(uint32_t));
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_batch_args, ctx->h_batch_args, size_t(batch) * 3u * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        cudaEvent_t ev_lm0, ev_lm1;
        cudaEventCreate(&ev_lm0); cudaEventCreate(&ev_lm1);
        launch_batch_pass(ctx, ctx->d_batch_args, ctx->d_batch_args + batch, batch, max_pos, 0u, 0u, 0u, ctx->d_batch_args + 2u * batch, slot_stride, true);
        cudaEventRecord(ev_lm0, ctx->stream);
        launch_rmsnorm_quant(ctx, ctx->b_h, ctx->final_norm, ctx->lm_head, 0u, batch);
        launch_linear_only(ctx, ctx->lm_head, ctx->b_logits_batch, 0u, batch, ctx->stream);
        twindragon_argmax_batched_f32<<<dim3(1, batch, 1), 256, 0, ctx->stream>>>(ctx->b_logits_batch, ctx->b_batch_argmax, ctx->vocab_size);
        cudaEventRecord(ev_lm1, ctx->stream);
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->h_batch_argmax, ctx->b_batch_argmax, size_t(batch) * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        float lm_ms = 0.0f; cudaEventElapsedTime(&lm_ms, ev_lm0, ev_lm1);
        cudaEventDestroy(ev_lm0); cudaEventDestroy(ev_lm1);
        std::fprintf(stderr, "[PROFILE_BATCH LMHead+Argmax batch=%u] %.2fms\n", batch, lm_ms);
        std::memcpy(out_next_tokens, ctx->h_batch_argmax, size_t(batch) * sizeof(uint32_t));
        if (out_gpu_ms) *out_gpu_ms = double(lm_ms);
        return;
    }
    if (do_prof_b && prof_b_seen[prof_b_key] == 0u) prof_b_seen[prof_b_key] = 1u;

    cudaGraphExec_t exec = get_or_capture_batch_decode_graph(ctx, batch, slot_stride, max_pos);
    std::memcpy(ctx->h_batch_args,              tokens,    size_t(batch) * sizeof(uint32_t));
    std::memcpy(ctx->h_batch_args + batch,      positions, size_t(batch) * sizeof(uint32_t));
    std::memcpy(ctx->h_batch_args + 2u * batch, slots,     size_t(batch) * sizeof(uint32_t));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
        ctx->d_batch_args, ctx->h_batch_args, size_t(batch) * 3u * sizeof(uint32_t),
        cudaMemcpyHostToDevice, ctx->stream
    ));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
        ctx->h_batch_argmax, ctx->b_batch_argmax, size_t(batch) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, ctx->stream
    ));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    std::memcpy(out_next_tokens, ctx->h_batch_argmax, size_t(batch) * sizeof(uint32_t));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_eval_probe_chunk(
    void* ptr,
    const uint32_t* tokens,       // [n_in] (first n-1 tokens of chunk)
    uint32_t n_in,
    uint32_t score_start,
    uint32_t n_scored,            // == n_in - score_start
    const uint32_t* targets,      // [n_scored]
    uint32_t topk,
    const uint32_t* ref_topk_ids, // [n_scored * topk]
    uint32_t* out_argmax,         // [n_scored]
    double* out_lse,              // [n_scored]
    float* out_target_logit,      // [n_scored]
    float* out_topk_logits,       // [n_scored * topk]
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || n_in == 0u || n_scored == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    ensure_kv_capacity(ctx, n_in);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    uint32_t sub_b = 32u;
    size_t bytes_64 = size_t(64u) * size_t(ctx->vocab_size) * sizeof(float);
    if (n_scored >= 64u && free_vram >= bytes_64 + (256ULL << 20)) {
        sub_b = 64u;
    } else if (free_vram < size_t(32u) * size_t(ctx->vocab_size) * sizeof(float) + (128ULL << 20)) {
        sub_b = 16u;
    }
    if (sub_b > n_scored) sub_b = n_scored;
    if (sub_b == 0u) sub_b = 1u;

    float*    d_eval_logits = cuda_alloc_copy<float>(nullptr, size_t(sub_b) * size_t(ctx->vocab_size) * sizeof(float));
    uint32_t* d_targets     = cuda_alloc_copy<uint32_t>(targets, size_t(n_scored) * sizeof(uint32_t));
    uint32_t* d_topk_ids    = (topk > 0u) ? cuda_alloc_copy<uint32_t>(ref_topk_ids, size_t(n_scored) * size_t(topk) * sizeof(uint32_t)) : nullptr;
    uint32_t* d_out_am      = cuda_alloc_copy<uint32_t>(nullptr, size_t(n_scored) * sizeof(uint32_t));
    double*   d_out_lse     = cuda_alloc_copy<double>(nullptr, size_t(n_scored) * sizeof(double));
    float*    d_out_tgt     = cuda_alloc_copy<float>(nullptr, size_t(n_scored) * sizeof(float));
    float*    d_out_tk      = (topk > 0u) ? cuda_alloc_copy<float>(nullptr, size_t(n_scored) * size_t(topk) * sizeof(float)) : nullptr;

    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    const uint32_t score_end = score_start + n_scored;
    for (uint32_t offset = 0u; offset < n_in; offset += ctx->batch_max) {
        uint32_t chunk = (n_in - offset > ctx->batch_max) ? ctx->batch_max : (n_in - offset);
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, offset, 0u, 0u);

        uint32_t lo = (offset > score_start) ? offset : score_start;
        uint32_t hi = (offset + chunk < score_end) ? (offset + chunk) : score_end;
        for (uint32_t p = lo; p < hi; p += sub_b) {
            uint32_t b = (hi - p > sub_b) ? sub_b : (hi - p);
            uint32_t s_off = p - score_start;
            const float* h_ptr = ctx->b_h + size_t(p - offset) * ctx->d;
            launch_rmsnorm_quant(ctx, h_ptr, ctx->final_norm, ctx->lm_head, 0u, b);
            launch_linear_only(ctx, ctx->lm_head, d_eval_logits, 0u, b, ctx->stream);
            twindragon_eval_probe_score_rows<<<b, 256, 0, ctx->stream>>>(
                d_eval_logits,
                d_targets + s_off,
                d_topk_ids ? (d_topk_ids + size_t(s_off) * topk) : nullptr,
                d_out_am + s_off,
                d_out_lse + s_off,
                d_out_tgt + s_off,
                d_out_tk ? (d_out_tk + size_t(s_off) * topk) : nullptr,
                ctx->vocab_size,
                topk
            );
        }
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_argmax, d_out_am, size_t(n_scored) * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_lse, d_out_lse, size_t(n_scored) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_target_logit, d_out_tgt, size_t(n_scored) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    if (topk > 0u) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(out_topk_logits, d_out_tk, size_t(n_scored) * size_t(topk) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }

    cudaFree(d_eval_logits);
    cudaFree(d_targets);
    if (d_topk_ids) cudaFree(d_topk_ids);
    cudaFree(d_out_am);
    cudaFree(d_out_lse);
    cudaFree(d_out_tgt);
    if (d_out_tk) cudaFree(d_out_tk);
}

void twindragon_cuda_destroy(void* ptr) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    invalidate_decode_graphs(ctx);
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->stream_aux1) cudaStreamSynchronize(ctx->stream_aux1);
    if (ctx->stream_aux2) cudaStreamSynchronize(ctx->stream_aux2);
    if (ctx->ev_start) cudaEventDestroy(ctx->ev_start);
    if (ctx->ev_end) cudaEventDestroy(ctx->ev_end);
    if (ctx->ev_fork) cudaEventDestroy(ctx->ev_fork);
    if (ctx->ev_join1) cudaEventDestroy(ctx->ev_join1);
    if (ctx->cublas) {
        std::lock_guard<std::mutex> lk(g_cuda_capture_mtx);
        cublasDestroy(ctx->cublas);
    }
    if (ctx->d_w_f16) cudaFree(ctx->d_w_f16);
    if (ctx->d_x_f16) cudaFree(ctx->d_x_f16);
    if (ctx->ev_join2) cudaEventDestroy(ctx->ev_join2);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->stream_aux1) cudaStreamDestroy(ctx->stream_aux1);
    if (ctx->stream_aux2) cudaStreamDestroy(ctx->stream_aux2);
    if (ctx->d_step_args) cudaFree(ctx->d_step_args);
    if (ctx->h_step_args) cudaFreeHost(ctx->h_step_args);
    if (ctx->h_argmax) cudaFreeHost(ctx->h_argmax);
    if (ctx->d_batch_args) cudaFree(ctx->d_batch_args);
    if (ctx->h_batch_args) cudaFreeHost(ctx->h_batch_args);
    if (ctx->h_batch_argmax) cudaFreeHost(ctx->h_batch_argmax);
    if (ctx->b_batch_argmax) cudaFree(ctx->b_batch_argmax);
    if (ctx->b_logits_batch) cudaFree(ctx->b_logits_batch);

    if (ctx->dummy_buf) cudaFree(ctx->dummy_buf);
    if (ctx->final_norm) cudaFree(ctx->final_norm);
    if (ctx->rope_cos) cudaFree(ctx->rope_cos);
    if (ctx->rope_sin) cudaFree(ctx->rope_sin);
    if (ctx->embed_bf16) cudaFree(ctx->embed_bf16);
    free_linear(ctx->lm_head);

    for (auto& layer : ctx->layers) {
        if (layer.input_norm) cudaFree(layer.input_norm);
        if (layer.post_attn_norm) cudaFree(layer.post_attn_norm);
        if (layer.has_q_norm && layer.q_norm) cudaFree(layer.q_norm);
        if (layer.has_k_norm && layer.k_norm) cudaFree(layer.k_norm);
        if (layer.q_bias) cudaFree(layer.q_bias);
        if (layer.k_bias) cudaFree(layer.k_bias);
        if (layer.v_bias) cudaFree(layer.v_bias);
        free_linear(layer.q_proj); free_linear(layer.k_proj);
        free_linear(layer.v_proj); free_linear(layer.o_proj);
        free_linear(layer.gate_proj); free_linear(layer.up_proj); free_linear(layer.down_proj);
        if (layer.moe.router_gate) cudaFree(layer.moe.router_gate);
        if (layer.moe.router_gate_f16) cudaFree(layer.moe.router_gate_f16);
        free_bank(layer.moe.exp_gate); free_bank(layer.moe.exp_up); free_bank(layer.moe.exp_down);
        free_linear(layer.moe.shared_gate); free_linear(layer.moe.shared_up); free_linear(layer.moe.shared_down);
        if (layer.moe.shared_expert_gate) cudaFree(layer.moe.shared_expert_gate);
        if (layer.k_cache) cudaFree(layer.k_cache);
        if (layer.v_cache) cudaFree(layer.v_cache);
        if (layer.k_scales) cudaFree(layer.k_scales);
        if (layer.v_scales) cudaFree(layer.v_scales);
    }

    if (ctx->d_tok_ids) cudaFree(ctx->d_tok_ids);
    if (ctx->b_h) cudaFree(ctx->b_h);
    if (ctx->b_xnorm) cudaFree(ctx->b_xnorm);
    if (ctx->b_xq8) cudaFree(ctx->b_xq8);
    if (ctx->b_xsc) cudaFree(ctx->b_xsc);
    if (ctx->b_q) cudaFree(ctx->b_q);
    if (ctx->b_k) cudaFree(ctx->b_k);
    if (ctx->b_v) cudaFree(ctx->b_v);
    if (ctx->b_attn) cudaFree(ctx->b_attn);
    if (ctx->b_gate) cudaFree(ctx->b_gate);
    if (ctx->b_up) cudaFree(ctx->b_up);
    if (ctx->b_logits) cudaFree(ctx->b_logits);
    if (ctx->b_verify_logits) cudaFree(ctx->b_verify_logits);
    if (ctx->b_argmax_val) cudaFree(ctx->b_argmax_val);
    if (ctx->b_argmax_idx) cudaFree(ctx->b_argmax_idx);
    if (ctx->b_argmax) cudaFree(ctx->b_argmax);
    if (ctx->b_gen_tokens) cudaFree(ctx->b_gen_tokens);
    if (ctx->b_gqa_part_m) cudaFree(ctx->b_gqa_part_m);
    if (ctx->b_gqa_part_l) cudaFree(ctx->b_gqa_part_l);
    if (ctx->b_gqa_part_o) cudaFree(ctx->b_gqa_part_o);
    if (ctx->b_batch_gqa_part_m) cudaFree(ctx->b_batch_gqa_part_m);
    if (ctx->b_batch_gqa_part_l) cudaFree(ctx->b_batch_gqa_part_l);
    if (ctx->b_batch_gqa_part_o) cudaFree(ctx->b_batch_gqa_part_o);
    if (ctx->b_topk_ids) cudaFree(ctx->b_topk_ids);
    if (ctx->b_topk_weights) cudaFree(ctx->b_topk_weights);
    if (ctx->b_router_logits) cudaFree(ctx->b_router_logits);
    if (ctx->b_moe_gate) cudaFree(ctx->b_moe_gate);
    if (ctx->b_moe_up) cudaFree(ctx->b_moe_up);
    if (ctx->b_moe_xq8) cudaFree(ctx->b_moe_xq8);
    if (ctx->b_moe_xsc) cudaFree(ctx->b_moe_xsc);
    if (ctx->b_shared_out) cudaFree(ctx->b_shared_out);
    if (ctx->b_expert_offsets) cudaFree(ctx->b_expert_offsets);
    if (ctx->b_expert_counts) cudaFree(ctx->b_expert_counts);
    if (ctx->b_bucket_pairs) cudaFree(ctx->b_bucket_pairs);
    if (ctx->b_tile_expert) cudaFree(ctx->b_tile_expert);
    if (ctx->b_tile_tbase) cudaFree(ctx->b_tile_tbase);
    if (ctx->d_num_tiles) cudaFree(ctx->d_num_tiles);
    if (ctx->d_router_counter) cudaFree(ctx->d_router_counter);
    if (ctx->b_moe_down) cudaFree(ctx->b_moe_down);
    delete ctx;
}

uint32_t twindragon_cuda_export_kv_f16(
    void* ptr,
    uint32_t layer,
    uint32_t start_pos,
    uint32_t count,
    uint16_t* out_k_f16,
    uint16_t* out_v_f16
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || ctx->kv_mode != 0u || layer >= ctx->n_layers) return 1u;
    if (count == 0u) return 0u;
    if (start_pos + count > ctx->kv_cap) return 2u;
    const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
    const size_t elem_off = size_t(start_pos) * kv_dim;
    const size_t bytes = size_t(count) * kv_dim * sizeof(__half);
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpy(
        out_k_f16, ctx->layers[layer].k_cache + elem_off, bytes, cudaMemcpyDeviceToHost
    ));
    TWINDRAGON_CUDA_CHECK(cudaMemcpy(
        out_v_f16, ctx->layers[layer].v_cache + elem_off, bytes, cudaMemcpyDeviceToHost
    ));
    return 0u;
}

uint32_t twindragon_cuda_import_kv_f16(
    void* ptr,
    uint32_t layer,
    uint32_t start_pos,
    uint32_t count,
    const uint16_t* in_k_f16,
    const uint16_t* in_v_f16
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || ctx->kv_mode != 0u || layer >= ctx->n_layers) return 1u;
    if (count == 0u) return 0u;
    ensure_kv_capacity_raw(ctx, start_pos + count, true);
    if (start_pos + count > ctx->kv_cap) return 2u;
    const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
    const size_t elem_off = size_t(start_pos) * kv_dim;
    const size_t bytes = size_t(count) * kv_dim * sizeof(__half);
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpy(
        ctx->layers[layer].k_cache + elem_off, in_k_f16, bytes, cudaMemcpyHostToDevice
    ));
    TWINDRAGON_CUDA_CHECK(cudaMemcpy(
        ctx->layers[layer].v_cache + elem_off, in_v_f16, bytes, cudaMemcpyHostToDevice
    ));
    return 0u;
}

void twindragon_cuda_step_hidden(
    void* ptr,
    uint32_t pos,
    uint32_t kv_offset,
    float* in_out_hidden,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ensure_kv_capacity_raw(ctx, kv_offset + pos + 1u, false);
    const size_t bytes = size_t(ctx->d) * sizeof(float);
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(ctx->b_h, in_out_hidden, bytes, cudaMemcpyHostToDevice, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    launch_batch_pass(ctx, nullptr, nullptr, 1u, pos, 0u, 0u, kv_offset);
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(in_out_hidden, ctx->b_h, bytes, cudaMemcpyDeviceToHost, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        TWINDRAGON_CUDA_CHECK(cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end));
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_dump_anchor_states(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t hook_layer,
    uint32_t pool_tok_idx,
    float* out_h_mid_norm,
    float* out_h_mid_raw_rms,
    float* out_h_final_norm,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || count == 0u || ctx->n_layers == 0u) {
        if (out_h_mid_raw_rms) *out_h_mid_raw_rms = 1.0f;
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    uint32_t eff_pool = (pool_tok_idx < count) ? pool_tok_idx : (count - 1u);
    uint32_t eff_count = eff_pool + 1u;
    uint32_t eff_hook = (hook_layer < ctx->n_layers) ? hook_layer : (ctx->n_layers - 1u);
    ensure_kv_capacity(ctx, eff_count);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    std::vector<float> h_raw(ctx->d, 0.0f);
    RmsNormParams np { ctx->d, ctx->eps };

    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t offset = 0u; offset < eff_count; offset += ctx->batch_max) {
        uint32_t chunk = (eff_count - offset > ctx->batch_max) ? ctx->batch_max : (eff_count - offset);
        bool is_last = (offset + chunk == eff_count);
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        if (!is_last) {
            launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, offset, 0u, 0u);
        } else {
            uint32_t local_i = chunk - 1u;
            const float* target_h = ctx->b_h + size_t(local_i) * ctx->d;
            launch_batch_pass(
                ctx, ctx->d_tok_ids, nullptr, chunk, offset, 0u, 0u,
                0u, nullptr, 0u, false, nullptr, 0u, 0u, int32_t(eff_hook)
            );
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                h_raw.data(), target_h, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
            ));
            twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
                target_h, ctx->layers[eff_hook].input_norm, ctx->b_xnorm, np
            );
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                out_h_mid_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
            ));
            launch_batch_pass(
                ctx, nullptr, nullptr, chunk, offset, 0u, 0u,
                0u, nullptr, 0u, false, nullptr, 0u, eff_hook, int32_t(ctx->n_layers)
            );
            twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
                target_h, ctx->final_norm, ctx->b_xnorm, np
            );
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                out_h_final_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
            ));
        }
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    if (out_h_mid_raw_rms) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < ctx->d; ++i) {
            double v = double(h_raw[i]);
            ss += v * v;
        }
        *out_h_mid_raw_rms = float(std::sqrt(ss / double(ctx->d > 0u ? ctx->d : 1u)));
    }
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_prefill_to_layer(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    uint32_t hook_layer,
    float* out_last_h_resid,
    float* out_last_h_norm,
    uint32_t* out_last_chunk_len,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || count == 0u || ctx->n_layers == 0u) {
        if (out_last_chunk_len) *out_last_chunk_len = 0u;
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    uint32_t eff_hook = (hook_layer < ctx->n_layers) ? hook_layer : (ctx->n_layers - 1u);
    ensure_kv_capacity(ctx, start_pos + count);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    RmsNormParams np { ctx->d, ctx->eps };
    uint32_t last_chunk = 0u;

    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
        uint32_t chunk = (count - offset > ctx->batch_max) ? ctx->batch_max : (count - offset);
        bool is_last = (offset + chunk == count);
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_tok_ids, tokens + offset, size_t(chunk) * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        if (!is_last) {
            launch_batch_pass(ctx, ctx->d_tok_ids, nullptr, chunk, start_pos + offset, 0u, 0u);
        } else {
            last_chunk = chunk;
            const float* last_h = ctx->b_h + size_t(chunk - 1u) * ctx->d;
            launch_batch_pass(
                ctx, ctx->d_tok_ids, nullptr, chunk, start_pos + offset, 0u, 0u,
                0u, nullptr, 0u, false, nullptr, 0u, 0u, int32_t(eff_hook)
            );
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                out_last_h_resid, last_h, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
            ));
            twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
                last_h, ctx->layers[eff_hook].input_norm, ctx->b_xnorm, np
            );
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                out_last_h_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
            ));
        }
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_last_chunk_len) *out_last_chunk_len = last_chunk;
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_prefill_from_layer(
    void* ptr,
    uint32_t last_chunk_len,
    uint32_t last_chunk_start_pos,
    uint32_t hook_layer,
    const float* in_last_h_resid,
    float* out_h_final_norm,
    float* out_logits,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || last_chunk_len == 0u || ctx->n_layers == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    uint32_t eff_hook = (hook_layer < ctx->n_layers) ? hook_layer : (ctx->n_layers - 1u);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    float* last_h = ctx->b_h + size_t(last_chunk_len - 1u) * ctx->d;
    RmsNormParams np { ctx->d, ctx->eps };

    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    if (in_last_h_resid != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            last_h, in_last_h_resid, d_bytes, cudaMemcpyHostToDevice, ctx->stream
        ));
    }
    launch_batch_pass(
        ctx, nullptr, nullptr, last_chunk_len, last_chunk_start_pos, 1u, 0u,
        0u, nullptr, 0u, false, nullptr, 0u, eff_hook, int32_t(ctx->n_layers)
    );
    if (out_h_final_norm != nullptr) {
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            last_h, ctx->final_norm, ctx->b_xnorm, np
        );
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_h_final_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    if (out_logits != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_step_with_hfinal(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    float* out_h_final_norm,
    float* out_logits,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    ensure_kv_capacity(ctx, pos + 1u);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    RmsNormParams np { ctx->d, ctx->eps };

    if (ctx->det_mode > 0u) {
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        launch_single_token_det_cuda(ctx, token_id, pos, 1u);
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    } else {
        cudaGraphExec_t exec = get_or_capture_decode_graph(ctx, pos, 1u, 0u);
        ctx->h_step_args[0] = token_id;
        ctx->h_step_args[1] = pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    }
    if (out_h_final_norm != nullptr) {
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            ctx->b_h, ctx->final_norm, ctx->b_xnorm, np
        );
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_h_final_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    if (out_logits != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_step_to_layer(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    uint32_t hook_layer,
    float* out_h_mid_resid,
    float* out_h_mid_norm,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || ctx->n_layers == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    uint32_t eff_hook = (hook_layer < ctx->n_layers) ? hook_layer : (ctx->n_layers - 1u);
    ensure_kv_capacity(ctx, pos + 1u);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    RmsNormParams np { ctx->d, ctx->eps };

    if (ctx->det_mode > 0u) {
        ctx->h_step_args[0] = token_id;
        ctx->h_step_args[1] = pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        launch_batch_pass(
            ctx, &ctx->d_step_args[0], &ctx->d_step_args[1], 1u, pos, 0u, 0u,
            0u, nullptr, 0u, false, nullptr, 0u, 0u, int32_t(eff_hook)
        );
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            ctx->b_h, ctx->layers[eff_hook].input_norm, ctx->b_xnorm, np
        );
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    } else {
        cudaGraphExec_t exec = get_or_capture_split_decode_graph(ctx, pos, eff_hook, false);
        ctx->h_step_args[0] = token_id;
        ctx->h_step_args[1] = pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            ctx->d_step_args, ctx->h_step_args, 2u * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    }
    if (out_h_mid_resid != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_h_mid_resid, ctx->b_h, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    if (out_h_mid_norm != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_h_mid_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}

void twindragon_cuda_step_from_layer(
    void* ptr,
    uint32_t pos,
    uint32_t hook_layer,
    const float* in_h_mid_resid,
    float* out_h_final_norm,
    float* out_logits,
    double* out_gpu_ms
) {
    auto* ctx = static_cast<TwindragonCudaCtx*>(ptr);
    if (!ctx || ctx->n_layers == 0u) {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return;
    }
    uint32_t eff_hook = (hook_layer < ctx->n_layers) ? hook_layer : (ctx->n_layers - 1u);
    const size_t d_bytes = size_t(ctx->d) * sizeof(float);
    RmsNormParams np { ctx->d, ctx->eps };

    if (ctx->det_mode > 0u) {
        if (in_h_mid_resid != nullptr) {
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                ctx->b_h, in_h_mid_resid, d_bytes, cudaMemcpyHostToDevice, ctx->stream
            ));
        }
        ctx->h_step_args[1] = pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            &ctx->d_step_args[1], &ctx->h_step_args[1], sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        launch_batch_pass(
            ctx, nullptr, &ctx->d_step_args[1], 1u, pos, 1u, 0u,
            0u, nullptr, 0u, false, nullptr, 0u, eff_hook, int32_t(ctx->n_layers)
        );
        twindragon_rmsnorm_f32<<<dim3(1, 1, 1), 256, 0, ctx->stream>>>(
            ctx->b_h, ctx->final_norm, ctx->b_xnorm, np
        );
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    } else {
        cudaGraphExec_t exec = get_or_capture_split_decode_graph(ctx, pos, eff_hook, true);
        if (in_h_mid_resid != nullptr) {
            TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
                ctx->b_h, in_h_mid_resid, d_bytes, cudaMemcpyHostToDevice, ctx->stream
            ));
        }
        ctx->h_step_args[1] = pos;
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            &ctx->d_step_args[1], &ctx->h_step_args[1], sizeof(uint32_t),
            cudaMemcpyHostToDevice, ctx->stream
        ));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaGraphLaunch(exec, ctx->stream));
        TWINDRAGON_CUDA_CHECK(cudaEventRecord(ctx->ev_end, ctx->stream));
    }
    if (out_h_final_norm != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_h_final_norm, ctx->b_xnorm, d_bytes, cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    if (out_logits != nullptr) {
        TWINDRAGON_CUDA_CHECK(cudaMemcpyAsync(
            out_logits, ctx->b_logits, size_t(ctx->vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    TWINDRAGON_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_gpu_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
        *out_gpu_ms = double(ms);
    }
}


} // extern "C"

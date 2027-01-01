// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// Zero-dependency Objective-C++ Apple Silicon Metal GPU Full-Model Transformer Runtime
// Compiled via crates/twindragon-runtime/build.rs on macOS and called from Rust via C FFI.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <utility>
#include <cstdlib>
#include <cstdio>

enum MetalProfStage {
    PROF_EMBED = 0,
    PROF_NORMQ,
    PROF_QKV,
    PROF_ROPE,
    PROF_ATTN,
    PROF_OPROJ,
    PROF_ROUTER,
    PROF_BUCKET,
    PROF_MOE_GU,
    PROF_MOE_SWIQ,
    PROF_MOE_DN,
    PROF_LMHEAD,
    PROF_COUNT
};

struct MetalProf {
    double ms[PROF_COUNT] = {};
    std::vector<std::pair<int, id<MTLCommandBuffer>>> pending;
    void flush_if_needed(size_t limit = 32u) {
        if (pending.size() < limit) return;
        [pending.back().second waitUntilCompleted];
        for (auto& kv : pending) {
            ms[kv.first] += (kv.second.GPUEndTime - kv.second.GPUStartTime) * 1e3;
        }
        pending.clear();
    }
    void finish() {
        if (pending.empty()) return;
        [pending.back().second waitUntilCompleted];
        for (auto& kv : pending) {
            ms[kv.first] += (kv.second.GPUEndTime - kv.second.GPUStartTime) * 1e3;
        }
        pending.clear();
    }
    void print(const char* tag, uint32_t batch, uint32_t pos) const {
        double tot = 0.0;
        for (int i = 0; i < PROF_COUNT; ++i) tot += ms[i];
        fprintf(stderr,
            "[METAL_PROF %s b=%u pos=%u] tot=%.2fms | emb=%.2f nq=%.2f qkv=%.2f rope=%.2f attn=%.2f o=%.2f rtr=%.2f bkt=%.2f gu=%.2f swiq=%.2f dn=%.2f lm=%.2f\n",
            tag, batch, pos, tot,
            ms[PROF_EMBED], ms[PROF_NORMQ], ms[PROF_QKV], ms[PROF_ROPE],
            ms[PROF_ATTN], ms[PROF_OPROJ], ms[PROF_ROUTER], ms[PROF_BUCKET],
            ms[PROF_MOE_GU], ms[PROF_MOE_SWIQ], ms[PROF_MOE_DN], ms[PROF_LMHEAD]);
    }
};

static constexpr uint32_t TWINDRAGON_ARGMAX_PARTS = 64u;
static constexpr uint32_t TWINDRAGON_GQA_MAX_SPLITS = 32u;
static constexpr uint32_t TWINDRAGON_CASCADE_MAX_SPLITS = 16u;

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
struct QkRopeKvParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
    uint32_t kv_offset;
};
struct GqaAttnParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos;
    float inv_sqrt_hd;
    uint32_t kv_offset;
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
    uint32_t kv_offset;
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
struct SigmoidGateAddParams {
    uint32_t dim;
};
struct MoeBucketParams {
    uint32_t pairs;
    uint32_t num_experts;
    uint32_t expert_budget;
    uint32_t tile_bn;
    uint32_t gu_tgs_x;
    uint32_t dn_tgs_x;
};
struct RouterGemmParams {
    uint32_t dim;
    uint32_t num_experts;
    uint32_t batch;
};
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
    uint32_t kv_mode;
};
struct QkRopeKvQuantParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
    uint32_t kv_mode;
    uint32_t kv_offset;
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
    uint32_t kv_mode;
    uint32_t kv_offset;
};
struct FlashAttnPrefillParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t pos;
    uint32_t batch;
    float inv_sqrt_hd;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t kv_mode;
    uint32_t kv_offset;
};
struct QkRopeKvBatchedParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
    float eps;
    uint32_t slot_stride;
    uint32_t shared_prefix_len;
    uint32_t kv_mode;
};
struct GqaBatchedParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    float inv_sqrt_hd;
    uint32_t slot_stride;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t kv_mode;
};
struct CascadePrefixParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t prefix_len;
    uint32_t batch;
    uint32_t n_splits;
    float inv_sqrt_hd;
    uint32_t kv_mode;
};
struct CascadeSuffixParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t prefix_len;
    uint32_t n_splits;
    uint32_t slot_stride;
    float inv_sqrt_hd;
    uint32_t group_elems;
    uint32_t num_groups;
    uint32_t has_rht;
    float qmax;
    uint32_t kv_mode;
};
struct MoeScatterReduceParams {
    uint32_t dim;
    uint32_t top_k;
};

struct MetalLinear {
    id<MTLBuffer> data;
    id<MTLBuffer> w_scales;   // half [rows * num_groups]
    id<MTLBuffer> rht_signs;  // char [cols] (or nil)
    uint32_t rows;
    uint32_t cols;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t k_bits;
    uint32_t has_rht;
    uint64_t signs_hash;
};

struct MetalExpertBank {
    id<MTLBuffer> data;       // contiguous [num_experts * data_stride]
    id<MTLBuffer> w_scales;   // contiguous half [num_experts * scale_stride]
    id<MTLBuffer> rht_signs;  // shared char[cols] (gate/up) or char[num_experts * cols] (down)
    uint32_t rows;
    uint32_t cols;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
    uint32_t groups_per_block;
    uint32_t k_bits;
    uint32_t has_rht;
    uint32_t data_stride;
    uint32_t scale_stride;
    uint64_t signs_hash;
};

struct MetalMoeLayer {
    id<MTLBuffer> router_gate;        // float [num_experts * d]
    id<MTLBuffer> router_gate_f16;    // half  [num_experts * d] (2x faster decode router!)
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t moe_inter;
    uint32_t norm_topk_prob;
    MetalExpertBank exp_gate;
    MetalExpertBank exp_up;
    MetalExpertBank exp_down;

    bool has_shared_expert;
    MetalLinear shared_gate;
    MetalLinear shared_up;
    MetalLinear shared_down;
    bool has_shared_gate;
    id<MTLBuffer> shared_expert_gate; // float [d] (or nil)
};

struct MetalLayer {
    id<MTLBuffer> input_norm;
    id<MTLBuffer> post_attn_norm;
    id<MTLBuffer> q_norm;
    id<MTLBuffer> k_norm;
    uint32_t q_norm_len;
    uint32_t k_norm_len;
    bool has_q_norm;
    bool has_k_norm;
    MetalLinear q_proj, k_proj, v_proj, o_proj;
    id<MTLBuffer> q_bias;
    id<MTLBuffer> k_bias;
    id<MTLBuffer> v_bias;
    bool is_moe;
    MetalLinear gate_proj, up_proj, down_proj;
    MetalMoeLayer moe;
    id<MTLBuffer> k_cache;  // half [kv_cap * kv_dim] (F16), int8 [kv_cap * kv_dim] (RHT-I8), or ushort [kv_cap * kv_dim/4] (RHT-Q4)
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scales; // half [kv_cap * n_kv_heads * 2] when kv_mode != 0
    id<MTLBuffer> v_scales;
};

static inline uint32_t k_bits_slot(uint32_t k_bits) {
    if (k_bits >= 1u && k_bits <= 5u) return k_bits;
    if (k_bits == 24u) return 6u;
    if (k_bits == 60u) return 7u;
    if (k_bits == 102u) return 8u;
    if (k_bits == 103u) return 9u;
    return 4u;
}

struct TwindragonMetalCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_rmsnorm_rht_quant;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_rht_quant;
    id<MTLComputePipelineState> pso_swiglu_rht_quant;
    id<MTLComputePipelineState> pso_matvec[10]; // indexed via k_bits_slot(): {1..5, 24->6, 60->7, 102->8, 103->9}
    id<MTLComputePipelineState> pso_matvec_nr1[10]; // high-occupancy 1-row/SG decode matvec
    id<MTLComputePipelineState> pso_small_batch[10]; // batch 2..4 streaming weight-reusing matvec
    id<MTLComputePipelineState> pso_matmat[10]; // 64x64x32 4-SG k128 matmat
    id<MTLComputePipelineState> pso_matmat_32x64[10]; // 32x64x32 4-SG k128 high-occupancy matmat
    id<MTLComputePipelineState> pso_matmat_16x32[10]; // 16x32x32 2-SG ultra-low-SRAM batched decode matmat
    id<MTLComputePipelineState> pso_dense_gu_silu[10]; // 32x64x32 fused Dense Gate+Up+SwiGLU
    id<MTLComputePipelineState> pso_qk_rope_kv;
    id<MTLComputePipelineState> pso_qk_full_rope_kv;
    id<MTLComputePipelineState> pso_qk_rope_kv_quant_hd128;
    id<MTLComputePipelineState> pso_gqa_fused_hd128;
    id<MTLComputePipelineState> pso_gqa_quant_hd128;
    id<MTLComputePipelineState> pso_gqa_splitk_s1;
    id<MTLComputePipelineState> pso_gqa_quant_splitk_s1;
    id<MTLComputePipelineState> pso_gqa_splitk_s2;
    id<MTLComputePipelineState> pso_flash_attn_prefill_hd128;
    id<MTLComputePipelineState> pso_flash_attn_prefill_quant_hd128;
    id<MTLComputePipelineState> pso_qk_rope_kv_batched;
    id<MTLComputePipelineState> pso_qk_rope_kv_quant_batched_hd128;
    id<MTLComputePipelineState> pso_gqa_batched_grouped_hd128;
    id<MTLComputePipelineState> pso_gqa_batched_generic_f16;
    id<MTLComputePipelineState> pso_gqa_cascade_prefix_mma_s1;
    id<MTLComputePipelineState> pso_gqa_cascade_suffix_merge_s2;
    id<MTLComputePipelineState> pso_argmax_batched;
    id<MTLComputePipelineState> pso_eval_probe_stats;
    id<MTLComputePipelineState> pso_gqa;
    id<MTLComputePipelineState> pso_embed_htwist;
    id<MTLComputePipelineState> pso_embed_bf16;
    id<MTLComputePipelineState> pso_argmax_s1;
    id<MTLComputePipelineState> pso_argmax_s2;
    id<MTLComputePipelineState> pso_add_bias;
    // MoE pipelines
    id<MTLComputePipelineState> pso_moe_router;
    id<MTLComputePipelineState> pso_moe_router_matvec_h;
    id<MTLComputePipelineState> pso_moe_router_gemm_f16;
    id<MTLComputePipelineState> pso_moe_router_topk_logits;
    id<MTLComputePipelineState> pso_rmsnorm_moe_router;
    id<MTLComputePipelineState> pso_moe_gate_up[10]; // indexed via k_bits_slot()
    id<MTLComputePipelineState> pso_moe_gate_up_dedup[10]; // batch 2..8 expert-dedup Gate+Up
    id<MTLComputePipelineState> pso_moe_swiglu_quant;
    id<MTLComputePipelineState> pso_moe_rht_quant;
    id<MTLComputePipelineState> pso_moe_down[10];    // indexed via k_bits_slot()
    id<MTLComputePipelineState> pso_moe_down_nr4[10]; // high-MLP 4-row/SG MoE Down decode
    id<MTLComputePipelineState> pso_moe_down_dedup[10]; // batch 2..8 expert-dedup Down
    id<MTLComputePipelineState> pso_sigmoid_gate_add;
    id<MTLComputePipelineState> pso_moe_bucket;
    id<MTLComputePipelineState> pso_moe_matmat[10];        // 64x32x32 compact indirect MoE matmat
    id<MTLComputePipelineState> pso_moe_matmat_64x16[10];  // 64x16x32 compact indirect MoE matmat
    id<MTLComputePipelineState> pso_moe_matmat_32x64[10];  // 32x64x32 high-occupancy MoE matmat
    id<MTLComputePipelineState> pso_moe_gu_silu_64x16[10]; // 64x16x32 fused MoE Gate+Up+SwiGLU
    id<MTLComputePipelineState> pso_moe_gu_silu_32x32[10]; // 32x32x32 high-occupancy fused MoE GU
    id<MTLComputePipelineState> pso_moe_gu_silu_32x64[10]; // 32x64x32 fused MoE Gate+Up+SwiGLU
    id<MTLComputePipelineState> pso_moe_scatter_reduce;
    // Bit-exact power-of-two shift-scale & deterministic IEEE-754 pipelines
    id<MTLComputePipelineState> pso_det_matvec_pow2[10];
    id<MTLComputePipelineState> pso_det_rmsnorm;
    id<MTLComputePipelineState> pso_det_rht64_quant_pow2;
    id<MTLComputePipelineState> pso_det_qk_norm_rope_kv;
    id<MTLComputePipelineState> pso_det_gqa_attn;
    id<MTLComputePipelineState> pso_det_silu_mul;
    id<MTLComputePipelineState> pso_det_moe_router;
    id<MTLComputePipelineState> pso_det_add_scaled;
    uint32_t det_mode;
    id residency_set; // MTLResidencySet on macOS 15+ (nil on older)
    bool residency_dirty;

    uint32_t d, inter, n_layers, n_q_heads, n_kv_heads, head_dim, vocab_size, max_seq, kv_cap, batch_max, kv_mode;
    uint32_t shared_prefix_len;
    float eps;
    float act_qmax;
    float moe_top_p;
    uint32_t moe_min_k;
    uint32_t moe_top_k_override;
    uint32_t moe_spec_budget;
    uint32_t moe_matmat_min_batch;
    bool profile_enabled;

    id<MTLBuffer> dummy_buf;
    id<MTLBuffer> final_norm;
    id<MTLBuffer> rope_cos;
    id<MTLBuffer> rope_sin;
    id<MTLBuffer> embed_bf16; // nil if tied to HTwist lm_head
    MetalLinear lm_head;
    std::vector<MetalLayer> layers;

    // GPU-resident batched activation scratch buffers (up to ctx->batch_max tokens)
    id<MTLBuffer> b_h;
    id<MTLBuffer> b_xnorm;
    id<MTLBuffer> b_xq8;
    id<MTLBuffer> b_xsc;
    id<MTLBuffer> b_q;
    id<MTLBuffer> b_k;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_attn;
    id<MTLBuffer> b_gate;
    id<MTLBuffer> b_up;
    id<MTLBuffer> b_logits;
    size_t verify_logits_cap;
    id<MTLBuffer> b_verify_logits;
    id<MTLBuffer> b_argmax_val;
    id<MTLBuffer> b_argmax_idx;
    id<MTLBuffer> b_argmax;
    size_t gen_tokens_cap;
    id<MTLBuffer> b_gen_tokens;
    id<MTLBuffer> b_gqa_part_m;
    id<MTLBuffer> b_gqa_part_l;
    id<MTLBuffer> b_gqa_part_o;
    size_t batch_args_cap;
    id<MTLBuffer> b_batch_args;
    id<MTLBuffer> b_batch_argmax;
    size_t cas_cap_batch;
    id<MTLBuffer> b_cas_part_m;
    id<MTLBuffer> b_cas_part_l;
    id<MTLBuffer> b_cas_part_o;

    // GPU-resident MoE activation scratch buffers (allocated on demand)
    size_t moe_pairs_cap;
    size_t moe_elems_cap;
    id<MTLBuffer> b_topk_ids;
    id<MTLBuffer> b_topk_weights;
    id<MTLBuffer> b_router_logits;
    id<MTLBuffer> b_moe_gate;
    id<MTLBuffer> b_moe_up;
    id<MTLBuffer> b_moe_xq8;
    id<MTLBuffer> b_moe_xsc;
    id<MTLBuffer> b_shared_out;
    id<MTLBuffer> b_expert_offsets;
    id<MTLBuffer> b_expert_counts;
    id<MTLBuffer> b_bucket_pairs;
    id<MTLBuffer> b_active_experts;
    id<MTLBuffer> b_tile_expert;
    id<MTLBuffer> b_tile_tbase;
    id<MTLBuffer> b_moe_indirect;
    id<MTLBuffer> b_moe_down;
};

static id<MTLBuffer> make_shared(id<MTLDevice> dev, const void* ptr, size_t bytes) {
    if (bytes == 0) bytes = 16;
    if (ptr) {
        return [dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
    }
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

// Read-only weight/norm buffer: Untracked hazard mode eliminates per-dispatch driver hazard tracking across 1000+ weight buffers!
static id<MTLBuffer> make_readonly(id<MTLDevice> dev, const void* ptr, size_t bytes) {
    if (bytes == 0) bytes = 16;
    const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    if (ptr) {
        return [dev newBufferWithBytes:ptr length:bytes options:opts];
    }
    return [dev newBufferWithLength:bytes options:opts];
}

static void ensure_residency(TwindragonMetalCtx* ctx) {
    if (!ctx->residency_dirty) return;
    ctx->residency_dirty = false;
    if (@available(macOS 15.0, *)) {
        if (ctx->residency_set == nil) {
            MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 2048;
            NSError* err = nil;
            id<MTLResidencySet> rset = [ctx->device newResidencySetWithDescriptor:desc error:&err];
            if (!rset) return;
            ctx->residency_set = rset;
            [ctx->queue addResidencySet:rset];
        }
        id<MTLResidencySet> rset = (id<MTLResidencySet>)ctx->residency_set;
        [rset removeAllAllocations];
        auto add_buf = [&](id<MTLBuffer> b) { if (b != nil) [rset addAllocation:b]; };
        auto add_lin = [&](const MetalLinear& m) { add_buf(m.data); add_buf(m.w_scales); add_buf(m.rht_signs); };
        auto add_bank = [&](const MetalExpertBank& b) { add_buf(b.data); add_buf(b.w_scales); add_buf(b.rht_signs); };
        add_buf(ctx->dummy_buf); add_buf(ctx->final_norm); add_buf(ctx->rope_cos); add_buf(ctx->rope_sin);
        add_buf(ctx->embed_bf16); add_lin(ctx->lm_head);
        for (const auto& l : ctx->layers) {
            add_buf(l.input_norm); add_buf(l.post_attn_norm); add_buf(l.q_norm); add_buf(l.k_norm);
            add_buf(l.q_bias); add_buf(l.k_bias); add_buf(l.v_bias);
            add_lin(l.q_proj); add_lin(l.k_proj); add_lin(l.v_proj); add_lin(l.o_proj);
            add_buf(l.k_cache); add_buf(l.v_cache); add_buf(l.k_scales); add_buf(l.v_scales);
            if (!l.is_moe) {
                add_lin(l.gate_proj); add_lin(l.up_proj); add_lin(l.down_proj);
            } else {
                add_buf(l.moe.router_gate); add_buf(l.moe.router_gate_f16);
                add_bank(l.moe.exp_gate); add_bank(l.moe.exp_up); add_bank(l.moe.exp_down);
                if (l.moe.has_shared_expert) {
                    add_lin(l.moe.shared_gate); add_lin(l.moe.shared_up); add_lin(l.moe.shared_down);
                    add_buf(l.moe.shared_expert_gate);
                }
            }
        }
        [rset commit];
    }
}

static id<MTLBuffer> make_private(id<MTLDevice> dev, size_t bytes) {
    if (bytes == 0) bytes = 16;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        fprintf(stderr, "[twindragon-metal] missing shader function: %s\n", name);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[twindragon-metal] pipeline error for %s: %s\n", name, err.localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_k(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, uint32_t k_bits) {
    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&k_bits type:MTLDataTypeUInt atIndex:0];
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                   constantValues:fc
                                            error:&err];
    if (!fn) {
        fprintf(stderr, "[twindragon-metal] missing shader function %s (K=%u): %s\n",
                name, k_bits, err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[twindragon-metal] pipeline error for %s (K=%u): %s\n",
                name, k_bits, err.localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

static void encode_quant_x(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    const MetalLinear& m,
    id<MTLBuffer> x_f32,
    uint32_t batch
) {
    RhtQuantParams qp {
        m.cols,
        (m.groups_per_block == 8u) ? 32u : 128u,
        m.num_groups,
        m.has_rht,
        ctx->act_qmax
    };
    [enc setComputePipelineState:ctx->pso_rht_quant];
    [enc setBuffer:x_f32 offset:0 atIndex:0];
    [enc setBuffer:(m.has_rht ? m.rht_signs : ctx->dummy_buf) offset:0 atIndex:1];
    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
    [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(m.cols / 128u, batch, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void encode_rmsnorm_quant_x_raw(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    id<MTLBuffer> x_buf,
    size_t x_offset,
    id<MTLBuffer> norm_w,
    uint32_t groups_per_block,
    uint32_t num_groups,
    uint32_t has_rht,
    id<MTLBuffer> rht_signs,
    uint32_t write_norm,
    uint32_t batch
) {
    if (ctx->d <= 4096u && (ctx->d % 128u == 0u)) {
        FusedRmsRhtQuantParams fp {
            ctx->d,
            ctx->eps,
            (groups_per_block == 8u) ? 32u : 128u,
            num_groups,
            has_rht,
            ctx->act_qmax,
            write_norm
        };
        uint32_t rms_threads = (ctx->d / 128u) * 32u;
        [enc setComputePipelineState:ctx->pso_rmsnorm_rht_quant];
        [enc setBuffer:x_buf offset:x_offset atIndex:0];
        [enc setBuffer:norm_w offset:0 atIndex:1];
        [enc setBuffer:(has_rht ? rht_signs : ctx->dummy_buf) offset:0 atIndex:2];
        [enc setBuffer:ctx->b_xnorm offset:0 atIndex:3];
        [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
        [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(rms_threads, 1, 1)];
    } else {
        RmsNormParams np { ctx->d, ctx->eps };
        [enc setComputePipelineState:ctx->pso_rmsnorm];
        [enc setBuffer:x_buf offset:x_offset atIndex:0];
        [enc setBuffer:norm_w offset:0 atIndex:1];
        [enc setBuffer:ctx->b_xnorm offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        RhtQuantParams qp {
            ctx->d,
            (groups_per_block == 8u) ? 32u : 128u,
            num_groups,
            has_rht,
            ctx->act_qmax
        };
        [enc setComputePipelineState:ctx->pso_rht_quant];
        [enc setBuffer:ctx->b_xnorm offset:0 atIndex:0];
        [enc setBuffer:(has_rht ? rht_signs : ctx->dummy_buf) offset:0 atIndex:1];
        [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
        [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ctx->d / 128u, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static void encode_rmsnorm_quant_x(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    id<MTLBuffer> x_buf,
    size_t x_offset,
    id<MTLBuffer> norm_w,
    const MetalLinear& m,
    uint32_t write_norm,
    uint32_t batch
) {
    encode_rmsnorm_quant_x_raw(
        enc, ctx, x_buf, x_offset, norm_w,
        m.groups_per_block, m.num_groups, m.has_rht, m.rht_signs,
        write_norm, batch
    );
}

static inline void bind_f600_lut(id<MTLComputeCommandEncoder> enc, uint32_t k_bits) {
    (void)enc; (void)k_bits;
}

static void encode_linear_only(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    const MetalLinear& m,
    id<MTLBuffer> out_f32,
    uint32_t add_residual,
    uint32_t batch
) {
    HTwistMatvecParams mp {
        m.rows,
        m.num_blocks,
        m.block_stride,
        m.num_groups,
        m.groups_per_block,
        add_residual,
        batch
    };
    uint32_t kb = k_bits_slot(m.k_bits);
    if (batch == 1u) {
        // NR=1 wins on smaller hidden dims (d<=2048: 2x TGs/core); NR=2 wins on d>=4096 & lm_head (amortizes x/make_x_pair)
        if (m.rows <= 8192u && m.cols < 4096u) {
            uint32_t tgs_x = (m.rows + 1u) / 2u;
            [enc setComputePipelineState:ctx->pso_matvec_nr1[kb]];
            [enc setBuffer:m.data offset:0 atIndex:0];
            [enc setBuffer:m.w_scales offset:0 atIndex:1];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
            [enc setBuffer:out_f32 offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            bind_f600_lut(enc, m.k_bits);
            [enc dispatchThreadgroups:MTLSizeMake(tgs_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            uint32_t tgs_x = (m.rows + 3u) / 4u;
            [enc setComputePipelineState:ctx->pso_matvec[kb]];
            [enc setBuffer:m.data offset:0 atIndex:0];
            [enc setBuffer:m.w_scales offset:0 atIndex:1];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
            [enc setBuffer:out_f32 offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            bind_f600_lut(enc, m.k_bits);
            [enc dispatchThreadgroups:MTLSizeMake(tgs_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    } else if (batch <= 2u) {
        uint32_t tgs_x = (m.rows + 3u) / 4u;
        [enc setComputePipelineState:ctx->pso_small_batch[kb]];
        [enc setBuffer:m.data offset:0 atIndex:0];
        [enc setBuffer:m.w_scales offset:0 atIndex:1];
        [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
        [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
        [enc setBuffer:out_f32 offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (batch <= 32u) {
        uint32_t tgs_x = (m.rows + 15u) / 16u;
        [enc setComputePipelineState:ctx->pso_matmat_16x32[kb]];
        [enc setBuffer:m.data offset:0 atIndex:0];
        [enc setBuffer:m.w_scales offset:0 atIndex:1];
        [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
        [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
        [enc setBuffer:out_f32 offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        bind_f600_lut(enc, m.k_bits);
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        const bool use_32x64 = (batch <= 256u || m.rows <= 8192u);
        if (use_32x64) {
            uint32_t tgs_x = (m.rows + 31u) / 32u;
            uint32_t tgs_y = (batch + 63u) / 64u;
            [enc setComputePipelineState:ctx->pso_matmat_32x64[kb]];
            [enc setBuffer:m.data offset:0 atIndex:0];
            [enc setBuffer:m.w_scales offset:0 atIndex:1];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
            [enc setBuffer:out_f32 offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            bind_f600_lut(enc, m.k_bits);
            [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint32_t tgs_x = (m.rows + 63u) / 64u;
            uint32_t tgs_y = (batch + 63u) / 64u;
            [enc setComputePipelineState:ctx->pso_matmat[kb]];
            [enc setBuffer:m.data offset:0 atIndex:0];
            [enc setBuffer:m.w_scales offset:0 atIndex:1];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
            [enc setBuffer:out_f32 offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            bind_f600_lut(enc, m.k_bits);
            [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

static void encode_argmax(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    id<MTLBuffer> logits_buf,
    size_t logits_offset,
    id<MTLBuffer> out_buf,
    size_t out_offset,
    uint32_t slot_idx = 0u
) {
    size_t part_off_f = size_t(slot_idx) * TWINDRAGON_ARGMAX_PARTS * sizeof(float);
    size_t part_off_u = size_t(slot_idx) * TWINDRAGON_ARGMAX_PARTS * sizeof(uint32_t);
    [enc setComputePipelineState:ctx->pso_argmax_s1];
    [enc setBuffer:logits_buf offset:logits_offset atIndex:0];
    [enc setBuffer:ctx->b_argmax_val offset:part_off_f atIndex:1];
    [enc setBuffer:ctx->b_argmax_idx offset:part_off_u atIndex:2];
    [enc setBytes:&ctx->vocab_size length:sizeof(ctx->vocab_size) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(TWINDRAGON_ARGMAX_PARTS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    uint32_t n_parts = TWINDRAGON_ARGMAX_PARTS;
    [enc setComputePipelineState:ctx->pso_argmax_s2];
    [enc setBuffer:ctx->b_argmax_val offset:part_off_f atIndex:0];
    [enc setBuffer:ctx->b_argmax_idx offset:part_off_u atIndex:1];
    [enc setBuffer:out_buf offset:out_offset atIndex:2];
    [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static inline bool same_quant_input(const MetalLinear& a, const MetalLinear& b) {
    return a.cols == b.cols
        && a.groups_per_block == b.groups_per_block
        && a.has_rht == b.has_rht
        && a.signs_hash == b.signs_hash;
}

static inline bool same_quant_bank_linear(const MetalExpertBank& a, const MetalLinear& b) {
    return a.cols == b.cols
        && a.groups_per_block == b.groups_per_block
        && a.has_rht == b.has_rht
        && a.signs_hash == b.signs_hash;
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

static void ensure_moe_scratch(TwindragonMetalCtx* ctx, uint32_t top_k, uint32_t moe_inter, bool need_shared_out) {
    size_t pairs = size_t(ctx->batch_max) * size_t(top_k);
    size_t elems = pairs * size_t(moe_inter);
    if (pairs > ctx->moe_pairs_cap) {
        ctx->moe_pairs_cap = pairs;
        ctx->b_topk_ids       = make_private(ctx->device, pairs * sizeof(uint32_t));
        ctx->b_topk_weights   = make_private(ctx->device, pairs * sizeof(float));
        ctx->b_router_logits  = make_private(ctx->device, size_t(ctx->batch_max) * 256u * sizeof(float));
        ctx->b_bucket_pairs   = make_private(ctx->device, pairs * sizeof(uint32_t));
        size_t max_tiles      = 256u + pairs / 16u + 32u;
        ctx->b_tile_expert    = make_private(ctx->device, max_tiles * sizeof(uint32_t));
        ctx->b_tile_tbase     = make_private(ctx->device, max_tiles * sizeof(uint32_t));
        ctx->b_moe_down       = make_private(ctx->device, pairs * size_t(ctx->d) * sizeof(float));
    }
    if (ctx->b_expert_offsets == nil) {
        ctx->b_expert_offsets = make_private(ctx->device, 256u * sizeof(uint32_t));
        ctx->b_expert_counts  = make_private(ctx->device, 256u * sizeof(uint32_t));
        ctx->b_active_experts = make_private(ctx->device, 256u * sizeof(uint32_t));
        ctx->b_moe_indirect   = make_private(ctx->device, 8u * sizeof(uint32_t));
    }
    if (elems > ctx->moe_elems_cap) {
        ctx->moe_elems_cap = elems;
        ctx->b_moe_gate = make_private(ctx->device, elems * sizeof(float));
        ctx->b_moe_up   = make_private(ctx->device, elems * sizeof(float));
        ctx->b_moe_xq8  = make_private(ctx->device, elems * sizeof(int8_t));
        ctx->b_moe_xsc  = make_private(ctx->device, (elems / 32u) * sizeof(float));
    }
    if (need_shared_out && ctx->b_shared_out == nil) {
        ctx->b_shared_out = make_private(ctx->device, size_t(ctx->batch_max) * ctx->d * sizeof(float));
    }
}

static const char* TWINDRAGON_DET_METAL_SRC = R"MSL(
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;

inline float td_ceil_pow2_f32(float v) {
    if (v <= 1e-15f) return 0.0f;
    uint bits = as_type<uint>(v);
    uint mant = bits & 0x007FFFFFu;
    uint exp  = (bits >> 23) & 0xFFu;
    if (mant != 0u) exp += 1u;
    if (exp >= 254u) exp = 254u;
    return as_type<float>(exp << 23);
}

inline float td_expf_det(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float kf = rint(x * 1.4426950408889634f);
    int n = int(kf);
    float r = x - kf * 0.693359375f;
    r = r + kf * 2.12194440e-4f;
    float p = 1.38888889e-3f;
    p = p * r + 8.33333333e-3f;
    p = p * r + 4.16666667e-2f;
    p = p * r + 1.66666667e-1f;
    p = p * r + 5.00000000e-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int e = n;
    while (e > 127) {
        p = p * as_type<float>((127u + 127u) << 23);
        e -= 127;
    }
    while (e < -126) {
        p = p * as_type<float>(1u << 23);
        e += 126;
    }
    return p * as_type<float>(uint(e + 127) << 23);
}

struct DetRmsParams { uint dim; float eps; };
kernel void td_det_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant DetRmsParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    float ss = 0.0f;
    for (uint i = 0u; i < p.dim; ++i) {
        float v = x[i];
        ss = ss + v * v;
    }
    float inv = 1.0f / sqrt(ss / float(p.dim) + p.eps);
    for (uint i = 0u; i < p.dim; ++i) {
        out[i] = (x[i] * inv) * w[i];
    }
}

struct DetRhtQuantParams {
    uint cols;
    uint group_elems;
    uint num_groups;
    uint has_rht;
    float qmax;
    uint signs_expert_slot; // 0xFFFFFFFFu for dense/shared signs; else k indexing topk_ids[k]*cols
};
kernel void td_det_rht64_quant_pow2(
    device const float* x       [[buffer(0)]],
    device const char*  signs   [[buffer(1)]],
    device char*        x_q     [[buffer(2)]],
    device float*       x_sc    [[buffer(3)]],
    device const uint*  topk_ids [[buffer(4)]],
    constant DetRhtQuantParams& p [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    const uint base128 = tile * 128u;
    if (base128 >= p.cols) return;
    size_t signs_off = (p.signs_expert_slot != 0xFFFFFFFFu)
        ? size_t(topk_ids[p.signs_expert_slot]) * size_t(p.cols)
        : 0;
    float buf[128];
    for (uint i = 0u; i < 128u; ++i) buf[i] = x[base128 + i];
    if (p.has_rht != 0u) {
        for (uint off = 0u; off < 128u; off += 64u) {
            for (uint i = 0u; i < 64u; ++i) {
                if (signs[signs_off + base128 + off + i] < 0) buf[off + i] = -buf[off + i];
            }
            for (uint h = 1u; h < 64u; h <<= 1) {
                for (uint i = 0u; i < 64u; i += (h << 1)) {
                    for (uint j = 0u; j < h; ++j) {
                        float a = buf[off + i + j];
                        float b = buf[off + i + j + h];
                        buf[off + i + j]     = a + b;
                        buf[off + i + j + h] = a - b;
                    }
                }
            }
            for (uint i = 0u; i < 64u; ++i) buf[off + i] = buf[off + i] * 0.125f;
        }
    }
    const uint ge = p.group_elems;
    const uint sub_groups = 128u / ge;
    for (uint sg = 0u; sg < sub_groups; ++sg) {
        uint g_off = sg * ge;
        uint gid = tile * sub_groups + sg;
        float amax = 0.0f;
        for (uint i = 0u; i < ge; ++i) {
            float av = fabs(buf[g_off + i]);
            if (av > amax) amax = av;
        }
        float sc = td_ceil_pow2_f32(amax / p.qmax);
        x_sc[gid] = sc;
        if (sc > 0.0f) {
            int ex = int((as_type<uint>(sc) >> 23) & 0xFFu) - 127;
            float inv_sc = as_type<float>(uint(127 - ex) << 23);
            for (uint i = 0u; i < ge; ++i) {
                float q = clamp(rint(buf[g_off + i] * inv_sc), -p.qmax, p.qmax);
                x_q[base128 + g_off + i] = char(int(q));
            }
        } else {
            for (uint i = 0u; i < ge; ++i) x_q[base128 + g_off + i] = 0;
        }
    }
}

struct DetQkRopeKvParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos;
    uint has_q_norm;
    uint has_k_norm;
    uint q_norm_len;
    uint k_norm_len;
    float eps;
};
kernel void td_det_qk_norm_rope_kv(
    device float*       q       [[buffer(0)]],
    device float*       k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device const float* rcos    [[buffer(5)]],
    device const float* rsin    [[buffer(6)]],
    device half*        k_cache [[buffer(7)]],
    device half*        v_cache [[buffer(8)]],
    constant DetQkRopeKvParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint hd = p.head_dim;
    const uint half_hd = hd >> 1;
    const uint kvd = p.n_kv_heads * hd;
    const uint qd  = p.n_q_heads * hd;
    if (p.has_k_norm != 0u) {
        if (p.k_norm_len == hd) {
            for (uint h = 0u; h < p.n_kv_heads; ++h) {
                uint base = h * hd;
                float ss = 0.0f;
                for (uint j = 0u; j < hd; ++j) { float val = k[base + j]; ss = ss + val * val; }
                float inv = 1.0f / sqrt(ss / float(hd) + p.eps);
                for (uint j = 0u; j < hd; ++j) k[base + j] = (k[base + j] * inv) * k_norm[j];
            }
        } else {
            float ss = 0.0f;
            for (uint j = 0u; j < kvd; ++j) { float val = k[j]; ss = ss + val * val; }
            float inv = 1.0f / sqrt(ss / float(kvd) + p.eps);
            for (uint j = 0u; j < kvd; ++j) k[j] = (k[j] * inv) * k_norm[j];
        }
    }
    if (p.has_q_norm != 0u) {
        if (p.q_norm_len == hd) {
            for (uint h = 0u; h < p.n_q_heads; ++h) {
                uint base = h * hd;
                float ss = 0.0f;
                for (uint j = 0u; j < hd; ++j) { float val = q[base + j]; ss = ss + val * val; }
                float inv = 1.0f / sqrt(ss / float(hd) + p.eps);
                for (uint j = 0u; j < hd; ++j) q[base + j] = (q[base + j] * inv) * q_norm[j];
            }
        } else {
            float ss = 0.0f;
            for (uint j = 0u; j < qd; ++j) { float val = q[j]; ss = ss + val * val; }
            float inv = 1.0f / sqrt(ss / float(qd) + p.eps);
            for (uint j = 0u; j < qd; ++j) q[j] = (q[j] * inv) * q_norm[j];
        }
    }
    device const float* cos_p = rcos + size_t(p.pos) * half_hd;
    device const float* sin_p = rsin + size_t(p.pos) * half_hd;
    for (uint h = 0u; h < p.n_kv_heads; ++h) {
        uint base = h * hd;
        for (uint j = 0u; j < half_hd; ++j) {
            float x0 = k[base + j];
            float x1 = k[base + j + half_hd];
            float c = cos_p[j]; float s = sin_p[j];
            k[base + j]           = x0 * c - x1 * s;
            k[base + j + half_hd] = x1 * c + x0 * s;
        }
    }
    for (uint h = 0u; h < p.n_q_heads; ++h) {
        uint base = h * hd;
        for (uint j = 0u; j < half_hd; ++j) {
            float x0 = q[base + j];
            float x1 = q[base + j + half_hd];
            float c = cos_p[j]; float s = sin_p[j];
            q[base + j]           = x0 * c - x1 * s;
            q[base + j + half_hd] = x1 * c + x0 * s;
        }
    }
    size_t off = size_t(p.pos) * kvd;
    for (uint i = 0u; i < kvd; ++i) {
        k_cache[off + i] = half(k[i]);
        v_cache[off + i] = half(v[i]);
    }
}

struct DetGqaParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos;
    float inv_sqrt_hd;
};
kernel void td_det_gqa_attn(
    device const float* q       [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant DetGqaParams& p    [[buffer(4)]],
    uint head [[thread_position_in_grid]]
) {
    if (head >= p.n_q_heads) return;
    const uint hd = p.head_dim;
    const uint kv_head = head / (p.n_q_heads / p.n_kv_heads);
    const uint kvd = p.n_kv_heads * hd;
    device const float* qh = q + head * hd;
    float scores[2048];
    float max_s = -INFINITY;
    for (uint t = 0u; t <= p.pos; ++t) {
        device const half* ks = k_cache + size_t(t) * kvd + kv_head * hd;
        float s = 0.0f;
        for (uint j = 0u; j < hd; ++j) s = s + qh[j] * float(ks[j]);
        s = s * p.inv_sqrt_hd;
        scores[t] = s;
        if (s > max_s) max_s = s;
    }
    float sum_exp = 0.0f;
    for (uint t = 0u; t <= p.pos; ++t) {
        float e = td_expf_det(scores[t] - max_s);
        scores[t] = e;
        sum_exp = sum_exp + e;
    }
    float inv_sum = 1.0f / sum_exp;
    device float* dst = out + head * hd;
    for (uint j = 0u; j < hd; ++j) dst[j] = 0.0f;
    for (uint t = 0u; t <= p.pos; ++t) {
        float w = scores[t] * inv_sum;
        device const half* vs = v_cache + size_t(t) * kvd + kv_head * hd;
        for (uint j = 0u; j < hd; ++j) dst[j] = dst[j] + w * float(vs[j]);
    }
}

kernel void td_det_silu_mul(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    constant uint&      n    [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + td_expf_det(-g));
    gate[i] = (g * sig) * up[i];
}

struct DetMoeRouterParams {
    uint dim;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
};
kernel void td_det_moe_router(
    device const float* x_norm      [[buffer(0)]],
    device const float* router_gate [[buffer(1)]],
    device uint*        topk_ids    [[buffer(2)]],
    device float*       topk_w      [[buffer(3)]],
    constant DetMoeRouterParams& p  [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    float rlogits[256];
    float rmax = -INFINITY;
    for (uint e = 0u; e < p.num_experts; ++e) {
        device const float* row = router_gate + size_t(e) * p.dim;
        float s = 0.0f;
        for (uint j = 0u; j < p.dim; ++j) s = s + row[j] * x_norm[j];
        rlogits[e] = s;
        if (s > rmax) rmax = s;
    }
    float rsum = 0.0f;
    for (uint e = 0u; e < p.num_experts; ++e) {
        float ex = td_expf_det(rlogits[e] - rmax);
        rlogits[e] = ex;
        rsum = rsum + ex;
    }
    float inv_rsum = 1.0f / rsum;
    for (uint e = 0u; e < p.num_experts; ++e) rlogits[e] = rlogits[e] * inv_rsum;
    bool used[256];
    for (uint e = 0u; e < p.num_experts; ++e) used[e] = false;
    float wsum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_i = 0u;
        float best_v = -1.0f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (!used[e] && rlogits[e] > best_v) {
                best_v = rlogits[e];
                best_i = e;
            }
        }
        used[best_i] = true;
        topk_ids[k] = best_i;
        topk_w[k] = best_v;
        wsum = wsum + best_v;
    }
    if (p.norm_topk_prob != 0u && wsum > 0.0f) {
        float inv_w = 1.0f / wsum;
        for (uint k = 0u; k < p.top_k; ++k) topk_w[k] = topk_w[k] * inv_w;
    }
}

struct DetAddScaledParams { uint n; uint slot; uint zero_first; };
kernel void td_det_add_scaled(
    device float*       acc    [[buffer(0)]],
    device const float* src    [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    constant DetAddScaledParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float w = (p.slot == 0xFFFFFFFFu) ? 1.0f : weights[p.slot];
    float base = (p.zero_first != 0u) ? 0.0f : acc[i];
    acc[i] = base + w * src[i];
}
)MSL";

extern "C" {

void* twindragon_metal_create(
    const char* msl_source,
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
    const uint16_t* embed_bf16 // nullable
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:msl_source];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[twindragon-metal] shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return nullptr;
        }

        auto* ctx = new TwindragonMetalCtx();
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        if (!ctx->queue) {
            delete ctx;
            return nullptr;
        }
        ctx->pso_rmsnorm_rht_quant = make_pso(dev, lib, "twindragon_rmsnorm_rht64_quant_x");
        ctx->pso_rmsnorm           = make_pso(dev, lib, "twindragon_rmsnorm_f32");
        ctx->pso_rht_quant         = make_pso(dev, lib, "twindragon_rht64_quant_x");
        ctx->pso_swiglu_rht_quant  = make_pso(dev, lib, "twindragon_swiglu_rht64_quant_x");
        const uint32_t k_list[9] = { 1u, 2u, 3u, 4u, 5u, 24u, 60u, 102u, 103u };
        for (uint32_t i = 0u; i < 9u; ++i) {
            uint32_t k = k_list[i];
            uint32_t s = k_bits_slot(k);
            ctx->pso_matvec[s]            = make_pso_k(dev, lib, "twindragon_htwist_dot_grouped_matvec", k);
            ctx->pso_matvec_nr1[s]        = make_pso_k(dev, lib, "twindragon_htwist_dot_grouped_matvec_nr1", k);
            ctx->pso_small_batch[s]       = make_pso_k(dev, lib, "twindragon_htwist_dot_small_batch", k);
            ctx->pso_matmat[s]            = make_pso_k(dev, lib, "twindragon_htwist_dot_grouped_matmat", k);
            ctx->pso_matmat_32x64[s]      = make_pso_k(dev, lib, "twindragon_htwist_dot_grouped_matmat_32x64", k);
            ctx->pso_matmat_16x32[s]      = make_pso_k(dev, lib, "twindragon_htwist_dot_grouped_matmat_16x32", k);
            ctx->pso_dense_gu_silu[s]     = make_pso_k(dev, lib, "twindragon_htwist_dense_gate_up_silu", k);
            ctx->pso_moe_gate_up[s]       = make_pso_k(dev, lib, "twindragon_htwist_moe_gate_up_matvec", k);
            ctx->pso_moe_gate_up_dedup[s] = make_pso_k(dev, lib, "twindragon_htwist_moe_gate_up_dedup", k);
            ctx->pso_moe_down[s]          = make_pso_k(dev, lib, "twindragon_htwist_moe_down_reduce", k);
            ctx->pso_moe_down_nr4[s]      = make_pso_k(dev, lib, "twindragon_htwist_moe_down_reduce_nr4", k);
            ctx->pso_moe_down_dedup[s]    = make_pso_k(dev, lib, "twindragon_htwist_moe_down_dedup", k);
            ctx->pso_moe_matmat[s]        = make_pso_k(dev, lib, "twindragon_htwist_moe_grouped_matmat", k);
            ctx->pso_moe_matmat_64x16[s]  = make_pso_k(dev, lib, "twindragon_htwist_moe_matmat_64x16", k);
            ctx->pso_moe_matmat_32x64[s]  = make_pso_k(dev, lib, "twindragon_htwist_moe_matmat_32x64", k);
            ctx->pso_moe_gu_silu_64x16[s] = make_pso_k(dev, lib, "twindragon_htwist_moe_gu_silu_64x16", k);
            ctx->pso_moe_gu_silu_32x32[s] = make_pso_k(dev, lib, "twindragon_htwist_moe_gu_silu_32x32", k);
            ctx->pso_moe_gu_silu_32x64[s] = make_pso_k(dev, lib, "twindragon_htwist_moe_gu_silu_32x64", k);
            ctx->pso_det_matvec_pow2[s]   = make_pso_k(dev, lib, "twindragon_det_matvec_pow2_i64", k);
        }
        {
            NSError* derr = nil;
            MTLCompileOptions* dopts = [MTLCompileOptions new];
            dopts.mathMode = MTLMathModeSafe;
            dopts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            id<MTLLibrary> dlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:TWINDRAGON_DET_METAL_SRC] options:dopts error:&derr];
            if (!dlib) {
                fprintf(stderr, "[twindragon-metal] det shader compile failed: %s\n", derr.localizedDescription.UTF8String);
                return nullptr;
            }
            ctx->pso_det_rmsnorm          = make_pso(dev, dlib, "td_det_rmsnorm");
            ctx->pso_det_rht64_quant_pow2 = make_pso(dev, dlib, "td_det_rht64_quant_pow2");
            ctx->pso_det_qk_norm_rope_kv  = make_pso(dev, dlib, "td_det_qk_norm_rope_kv");
            ctx->pso_det_gqa_attn         = make_pso(dev, dlib, "td_det_gqa_attn");
            ctx->pso_det_silu_mul         = make_pso(dev, dlib, "td_det_silu_mul");
            ctx->pso_det_moe_router       = make_pso(dev, dlib, "td_det_moe_router");
            ctx->pso_det_add_scaled       = make_pso(dev, dlib, "td_det_add_scaled");
        }
        ctx->det_mode = 0u;
        ctx->pso_qk_rope_kv             = make_pso(dev, lib, "twindragon_qk_norm_rope_kv_write");
        ctx->pso_qk_full_rope_kv        = make_pso(dev, lib, "twindragon_qk_norm_full_rope_kv_write");
        ctx->pso_qk_rope_kv_quant_hd128 = make_pso(dev, lib, "twindragon_qk_norm_rope_kv_write_quant_hd128");
        ctx->pso_gqa_fused_hd128        = make_pso(dev, lib, "twindragon_gqa_rht64_quant_x_hd128");
        ctx->pso_gqa_quant_hd128        = make_pso(dev, lib, "twindragon_gqa_quant_rht64_quant_x_hd128");
        ctx->pso_gqa_splitk_s1          = make_pso(dev, lib, "twindragon_gqa_grouped_splitk_s1");
        ctx->pso_gqa_quant_splitk_s1    = make_pso(dev, lib, "twindragon_gqa_quant_grouped_splitk_s1");
        ctx->pso_gqa_splitk_s2          = make_pso(dev, lib, "twindragon_gqa_grouped_splitk_s2");
        ctx->pso_flash_attn_prefill_hd128       = make_pso(dev, lib, "twindragon_flash_attn_prefill_hd128");
        ctx->pso_flash_attn_prefill_quant_hd128 = make_pso(dev, lib, "twindragon_flash_attn_prefill_quant_hd128");
        ctx->pso_qk_rope_kv_batched             = make_pso(dev, lib, "twindragon_qk_norm_rope_kv_write_batched");
        ctx->pso_qk_rope_kv_quant_batched_hd128 = make_pso(dev, lib, "twindragon_qk_norm_rope_kv_write_quant_batched_hd128");
        ctx->pso_gqa_batched_grouped_hd128      = make_pso(dev, lib, "twindragon_gqa_batched_grouped_hd128");
        ctx->pso_gqa_batched_generic_f16        = make_pso(dev, lib, "twindragon_gqa_batched_generic_f16");
        ctx->pso_gqa_cascade_prefix_mma_s1      = make_pso(dev, lib, "twindragon_gqa_cascade_prefix_mma_s1");
        ctx->pso_gqa_cascade_suffix_merge_s2    = make_pso(dev, lib, "twindragon_gqa_cascade_suffix_merge_s2");
        ctx->pso_argmax_batched                 = make_pso(dev, lib, "twindragon_argmax_batched_f32");
        ctx->pso_eval_probe_stats               = make_pso(dev, lib, "twindragon_eval_probe_stats_f32");
        ctx->pso_gqa                    = make_pso(dev, lib, "twindragon_gqa_attention_f16");
        ctx->pso_embed_htwist       = make_pso(dev, lib, "twindragon_embed_htwist");
        ctx->pso_embed_bf16         = make_pso(dev, lib, "twindragon_embed_bf16");
        ctx->pso_argmax_s1          = make_pso(dev, lib, "twindragon_argmax_stage1_f32");
        ctx->pso_argmax_s2          = make_pso(dev, lib, "twindragon_argmax_stage2_f32");
        ctx->pso_add_bias               = make_pso(dev, lib, "twindragon_add_bias_f32");
        ctx->pso_moe_router             = make_pso(dev, lib, "twindragon_moe_router_topk");
        ctx->pso_moe_router_matvec_h    = make_pso(dev, lib, "twindragon_moe_router_matvec_from_h");
        ctx->pso_moe_router_gemm_f16    = make_pso(dev, lib, "twindragon_moe_router_gemm_f16");
        ctx->pso_moe_router_topk_logits = make_pso(dev, lib, "twindragon_moe_router_topk_from_logits");
        ctx->pso_rmsnorm_moe_router     = make_pso(dev, lib, "twindragon_rmsnorm_rht64_quant_moe_router");
        ctx->pso_moe_swiglu_quant   = make_pso(dev, lib, "twindragon_moe_swiglu_rht64_quant_x");
        ctx->pso_moe_rht_quant      = make_pso(dev, lib, "twindragon_moe_rht64_quant_x");
        ctx->pso_sigmoid_gate_add   = make_pso(dev, lib, "twindragon_sigmoid_gate_add");
        ctx->pso_moe_bucket         = make_pso(dev, lib, "twindragon_moe_bucket_tokens");
        ctx->pso_moe_scatter_reduce = make_pso(dev, lib, "twindragon_moe_scatter_reduce");

        ctx->d = d;
        ctx->inter = inter;
        ctx->n_layers = n_layers;
        ctx->n_q_heads = n_q_heads;
        ctx->n_kv_heads = n_kv_heads;
        ctx->head_dim = head_dim;
        ctx->vocab_size = vocab_size;
        ctx->max_seq = max_seq;
        ctx->kv_cap = (max_seq < 2048u) ? (max_seq > 0u ? max_seq : 1u) : 2048u;
        uint64_t ws_bytes = [dev recommendedMaxWorkingSetSize];
        ctx->batch_max = (ws_bytes >= (48ULL << 30)) ? 2048u : ((inter <= 4096u) ? 512u : 256u);
        if (const char* env_bm = getenv("TWINDRAGON_METAL_BATCH_MAX")) {
            long v = strtol(env_bm, nullptr, 10);
            if (v >= 64 && v <= 4096) ctx->batch_max = uint32_t(v);
        }
        const char* env_prof = getenv("TWINDRAGON_METAL_PROFILE");
        ctx->profile_enabled = (env_prof && env_prof[0] != '\0' && env_prof[0] != '0');
        ctx->residency_set = nil;
        ctx->residency_dirty = true;
        ctx->kv_mode = 0u; // Default: strictly lossless FP16 KV cache
        ctx->shared_prefix_len = 0u;
        ctx->batch_args_cap = 0u;
        ctx->b_batch_args = nil;
        ctx->b_batch_argmax = nil;
        ctx->cas_cap_batch = 0u;
        ctx->b_cas_part_m = nil;
        ctx->b_cas_part_l = nil;
        ctx->b_cas_part_o = nil;
        ctx->eps = eps;
        ctx->act_qmax = 127.0f;
        ctx->moe_top_p = 1.0f; // Default: strictly lossless exact static top_k
        ctx->moe_min_k = 0u;
        ctx->moe_top_k_override = 0u;
        ctx->moe_spec_budget = 0u;      // Default: strictly lossless unlimited unique experts
        ctx->moe_matmat_min_batch = 8u; // Empirically optimal: streaming matvec for B<8, grouped GEMM for B>=8!

        ctx->dummy_buf  = make_readonly(dev, nullptr, 64);
        ctx->final_norm = make_readonly(dev, final_norm, d * sizeof(float));
        ctx->rope_cos   = make_readonly(dev, rope_cos, size_t(max_seq) * (head_dim / 2) * sizeof(float));
        ctx->rope_sin   = make_readonly(dev, rope_sin, size_t(max_seq) * (head_dim / 2) * sizeof(float));
        ctx->embed_bf16 = embed_bf16 ? make_readonly(dev, embed_bf16, size_t(vocab_size) * d * sizeof(uint16_t)) : nil;

        uint32_t max_col = d > inter ? d : inter;
        uint32_t q_dim = n_q_heads * head_dim;
        if (q_dim > max_col) max_col = q_dim;
        uint32_t kv_dim = n_kv_heads * head_dim;

        // Batched GPU-private activation scratch buffers (up to ctx->batch_max tokens)
        const size_t bm = ctx->batch_max;
        ctx->b_h      = make_private(dev, bm * d * sizeof(float));
        ctx->b_xnorm  = make_private(dev, bm * d * sizeof(float));
        ctx->b_xq8    = make_private(dev, bm * max_col * sizeof(int8_t));
        ctx->b_xsc    = make_private(dev, bm * (max_col / 32u) * sizeof(float));
        ctx->b_q      = make_private(dev, bm * q_dim * sizeof(float));
        ctx->b_k      = make_private(dev, bm * kv_dim * sizeof(float));
        ctx->b_v      = make_private(dev, bm * kv_dim * sizeof(float));
        ctx->b_attn   = make_private(dev, bm * q_dim * sizeof(float));
        ctx->b_gate   = make_private(dev, bm * inter * sizeof(float));
        ctx->b_up     = make_private(dev, bm * inter * sizeof(float));
        ctx->b_logits          = make_shared(dev, nullptr, size_t(vocab_size) * sizeof(float));
        ctx->verify_logits_cap = 0u;
        ctx->b_verify_logits   = nil;
        ctx->b_argmax_val      = make_private(dev, 16u * TWINDRAGON_ARGMAX_PARTS * sizeof(float));
        ctx->b_argmax_idx      = make_private(dev, 16u * TWINDRAGON_ARGMAX_PARTS * sizeof(uint32_t));
        ctx->b_argmax     = make_shared(dev, nullptr, 16);
        ctx->gen_tokens_cap = 256u;
        ctx->b_gen_tokens = make_shared(dev, nullptr, ctx->gen_tokens_cap * sizeof(uint32_t));
        ctx->b_gqa_part_m = make_private(dev, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * sizeof(float));
        ctx->b_gqa_part_l = make_private(dev, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * sizeof(float));
        ctx->b_gqa_part_o = make_private(dev, size_t(n_q_heads) * TWINDRAGON_GQA_MAX_SPLITS * 128u * sizeof(float));

        ctx->layers.resize(n_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            ctx->layers[l].q_bias = nil;
            ctx->layers[l].k_bias = nil;
            ctx->layers[l].v_bias = nil;
            ctx->layers[l].k_cache = make_private(dev, size_t(ctx->kv_cap) * kv_dim * sizeof(uint16_t));
            ctx->layers[l].v_cache = make_private(dev, size_t(ctx->kv_cap) * kv_dim * sizeof(uint16_t));
            ctx->layers[l].k_scales = nil;
            ctx->layers[l].v_scales = nil;
        }
        return ctx;
    }
}

static size_t kv_token_bytes(const TwindragonMetalCtx* ctx) {
    const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
    if (ctx->kv_mode == 2u) return kv_dim / 2u;              // packed 4-bit (64 B per head)
    if (ctx->kv_mode == 1u) return kv_dim;                   // int8 (128 B per head)
    return kv_dim * sizeof(uint16_t);                        // FP16 (256 B per head)
}

static size_t kv_scale_token_bytes(const TwindragonMetalCtx* ctx) {
    if (ctx->kv_mode == 0u) return 0u;
    return size_t(ctx->n_kv_heads) * 2u * sizeof(uint16_t);  // half2 per head-token (4 B per head)
}

static void ensure_kv_capacity_raw(TwindragonMetalCtx* ctx, uint32_t needed, bool clamp_max_seq = false) {
    if (needed <= ctx->kv_cap) return;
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

    std::vector<id<MTLBuffer>> new_k(ctx->n_layers);
    std::vector<id<MTLBuffer>> new_v(ctx->n_layers);
    std::vector<id<MTLBuffer>> new_ks(ctx->n_layers);
    std::vector<id<MTLBuffer>> new_vs(ctx->n_layers);
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        new_k[l] = make_private(ctx->device, new_bytes);
        new_v[l] = make_private(ctx->device, new_bytes);
        if (sc_tok_b > 0u) {
            new_ks[l] = make_private(ctx->device, new_sc_bytes);
            new_vs[l] = make_private(ctx->device, new_sc_bytes);
        }
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        [blit copyFromBuffer:ctx->layers[l].k_cache sourceOffset:0 toBuffer:new_k[l] destinationOffset:0 size:old_bytes];
        [blit copyFromBuffer:ctx->layers[l].v_cache sourceOffset:0 toBuffer:new_v[l] destinationOffset:0 size:old_bytes];
        if (sc_tok_b > 0u) {
            [blit copyFromBuffer:ctx->layers[l].k_scales sourceOffset:0 toBuffer:new_ks[l] destinationOffset:0 size:old_sc_bytes];
            [blit copyFromBuffer:ctx->layers[l].v_scales sourceOffset:0 toBuffer:new_vs[l] destinationOffset:0 size:old_sc_bytes];
        }
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        ctx->layers[l].k_cache = new_k[l];
        ctx->layers[l].v_cache = new_v[l];
        if (sc_tok_b > 0u) {
            ctx->layers[l].k_scales = new_ks[l];
            ctx->layers[l].v_scales = new_vs[l];
        }
    }
    ctx->kv_cap = new_cap;
    ctx->residency_dirty = true;
}

static void ensure_kv_capacity(TwindragonMetalCtx* ctx, uint32_t needed) {
    if (needed > ctx->max_seq) needed = ctx->max_seq;
    ensure_kv_capacity_raw(ctx, needed, true);
}

static void ensure_batch_decode_scratch(TwindragonMetalCtx* ctx, uint32_t batch, bool need_cascade) {
    if (batch > ctx->batch_args_cap) {
        size_t cap = ctx->batch_args_cap > 0u ? ctx->batch_args_cap : 16u;
        while (cap < batch) cap *= 2u;
        ctx->batch_args_cap = cap;
        ctx->b_batch_args = make_shared(ctx->device, nullptr, cap * 3u * sizeof(uint32_t));
        ctx->b_batch_argmax = make_shared(ctx->device, nullptr, cap * sizeof(uint32_t));
    }
    size_t need_logits = size_t(batch) * size_t(ctx->vocab_size);
    if (need_logits > ctx->verify_logits_cap) {
        ctx->verify_logits_cap = need_logits;
        ctx->b_verify_logits = make_private(ctx->device, need_logits * sizeof(float));
    }
    if (need_cascade && batch > ctx->cas_cap_batch) {
        size_t cap = ctx->cas_cap_batch > 0u ? ctx->cas_cap_batch : 16u;
        while (cap < batch) cap *= 2u;
        ctx->cas_cap_batch = cap;
        size_t n_slots = cap * size_t(ctx->n_q_heads) * TWINDRAGON_CASCADE_MAX_SPLITS;
        ctx->b_cas_part_m = make_private(ctx->device, n_slots * sizeof(float));
        ctx->b_cas_part_l = make_private(ctx->device, n_slots * sizeof(float));
        ctx->b_cas_part_o = make_private(ctx->device, n_slots * 128u * sizeof(float));
    }
}

static uint32_t calc_cascade_prefix_splits(const TwindragonMetalCtx* ctx, uint32_t batch, uint32_t prefix_len) {
    uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
    uint32_t q_tiles = (batch * gqa_group + 31u) / 32u;
    uint32_t base_tgs = ctx->n_kv_heads * q_tiles;
    uint32_t max_by_p = (prefix_len + 31u) / 32u;
    if (max_by_p < 1u) max_by_p = 1u;
    // Target ~80-120 TGs across 40 M4 Max cores (capped at TWINDRAGON_CASCADE_MAX_SPLITS = 16)
    uint32_t target = (base_tgs > 0u) ? ((80u + base_tgs - 1u) / base_tgs) : 16u;
    if (target < 2u && prefix_len >= 512u) target = 2u;
    if (target < 1u) target = 1u;
    if (target > TWINDRAGON_CASCADE_MAX_SPLITS) target = TWINDRAGON_CASCADE_MAX_SPLITS;
    if (target > max_by_p) target = max_by_p;
    return target;
}

// Opt-in KV cache quantization mode: 0 = F16 (default lossless), 1 = RHT-I8, 2 = RHT-Q4 (requires head_dim == 128).
// Reallocates KV buffers cleanly (call before starting a sequence).
uint32_t twindragon_metal_set_kv_mode(void* ptr, uint32_t kv_mode) {
    @autoreleasepool {
        if (!ptr) return 0u;
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        uint32_t desired = (kv_mode <= 2u && ctx->head_dim == 128u) ? kv_mode : 0u;
        if (desired == ctx->kv_mode) return ctx->kv_mode;
        ctx->kv_mode = desired;
        const size_t bytes = size_t(ctx->kv_cap) * kv_token_bytes(ctx);
        const size_t sc_bytes = size_t(ctx->kv_cap) * kv_scale_token_bytes(ctx);
        for (uint32_t l = 0; l < ctx->n_layers; ++l) {
            ctx->layers[l].k_cache = make_private(ctx->device, bytes);
            ctx->layers[l].v_cache = make_private(ctx->device, bytes);
            ctx->layers[l].k_scales = (sc_bytes > 0u) ? make_private(ctx->device, sc_bytes) : nil;
            ctx->layers[l].v_scales = (sc_bytes > 0u) ? make_private(ctx->device, sc_bytes) : nil;
        }
        ctx->residency_dirty = true;
        return ctx->kv_mode;
    }
}

uint32_t twindragon_metal_kv_mode(void* ptr) {
    if (!ptr) return 0u;
    return static_cast<TwindragonMetalCtx*>(ptr)->kv_mode;
}

// Opt-in dynamic Top-P / adaptive Top-K MoE routing & draft top_k override.
// Default: top_p = 1.0f, min_k = 0, top_k_override = 0 (strictly lossless exact static top_k).
void twindragon_metal_set_moe_routing(void* ptr, float top_p, uint32_t min_k, uint32_t top_k_override) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
    ctx->moe_top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    ctx->moe_min_k = min_k;
    ctx->moe_top_k_override = top_k_override;
}

void twindragon_metal_set_moe_spec_config(void* ptr, uint32_t expert_budget, uint32_t matmat_min_batch) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
    ctx->moe_spec_budget = expert_budget;
    if (matmat_min_batch >= 2u) {
        ctx->moe_matmat_min_batch = matmat_min_batch;
    }
}

void twindragon_metal_set_act_qmax(void* ptr, float qmax) {
    if (!ptr) return;
    auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
    ctx->act_qmax = (qmax >= 1.0f && qmax <= 127.0f) ? qmax : 127.0f;
}

void twindragon_metal_set_shared_prefix(void* ptr, uint32_t prefix_len) {
    static_cast<TwindragonMetalCtx*>(ptr)->shared_prefix_len = prefix_len;
}

uint32_t twindragon_metal_kv_cap(void* ptr) {
    if (!ptr) return 0u;
    return static_cast<TwindragonMetalCtx*>(ptr)->kv_cap;
}

void twindragon_metal_set_qkv_bias(
    void* ptr, uint32_t l,
    const float* q_bias, uint32_t q_len,
    const float* k_bias, uint32_t k_len,
    const float* v_bias, uint32_t v_len
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        auto& layer = ctx->layers[l];
        layer.q_bias = (q_bias && q_len > 0u) ? make_shared(ctx->device, q_bias, size_t(q_len) * sizeof(float)) : nil;
        layer.k_bias = (k_bias && k_len > 0u) ? make_shared(ctx->device, k_bias, size_t(k_len) * sizeof(float)) : nil;
        layer.v_bias = (v_bias && v_len > 0u) ? make_shared(ctx->device, v_bias, size_t(v_len) * sizeof(float)) : nil;
    }
}

static MetalLinear upload_linear(
    id<MTLDevice> dev,
    const uint8_t* data, size_t data_len,
    const uint16_t* scales_f16, size_t scales_len,
    const int8_t* signs, uint32_t has_rht,
    uint32_t rows, uint32_t cols,
    uint32_t num_blocks, uint32_t block_stride,
    uint32_t num_groups, uint32_t groups_per_block,
    uint32_t k_bits
) {
    MetalLinear m{};
    m.data = make_readonly(dev, data, data_len);
    m.w_scales = make_readonly(dev, scales_f16, scales_len * sizeof(uint16_t));
    m.rht_signs = has_rht ? make_readonly(dev, signs, cols) : nil;
    m.rows = rows;
    m.cols = cols;
    m.num_blocks = num_blocks;
    m.block_stride = block_stride;
    m.num_groups = num_groups;
    m.groups_per_block = groups_per_block;
    m.k_bits = k_bits;
    m.has_rht = has_rht;
    uint64_t h = 14695981039346656037ULL;
    if (has_rht && signs) {
        for (uint32_t i = 0; i < cols; ++i) {
            h ^= uint64_t(uint8_t(signs[i]));
            h *= 1099511628211ULL;
        }
    }
    m.signs_hash = h;
    return m;
}

void twindragon_metal_set_layer_norms(
    void* ptr, uint32_t l,
    const float* input_norm, const float* post_attn_norm,
    const float* q_norm, uint32_t q_norm_len,
    const float* k_norm, uint32_t k_norm_len
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        auto& layer = ctx->layers[l];
        layer.input_norm = make_shared(ctx->device, input_norm, ctx->d * sizeof(float));
        layer.post_attn_norm = make_shared(ctx->device, post_attn_norm, ctx->d * sizeof(float));
        layer.q_norm_len = (q_norm != nullptr) ? q_norm_len : 0u;
        layer.k_norm_len = (k_norm != nullptr) ? k_norm_len : 0u;
        layer.has_q_norm = (layer.q_norm_len > 0u);
        layer.has_k_norm = (layer.k_norm_len > 0u);
        layer.q_norm = layer.has_q_norm ? make_shared(ctx->device, q_norm, size_t(layer.q_norm_len) * sizeof(float)) : ctx->dummy_buf;
        layer.k_norm = layer.has_k_norm ? make_shared(ctx->device, k_norm, size_t(layer.k_norm_len) * sizeof(float)) : ctx->dummy_buf;
    }
}

// proj_id: 0=q, 1=k, 2=v, 3=o, 4=gate, 5=up, 6=down, 7=lm_head (ignores l),
//          8=shared_gate, 9=shared_up, 10=shared_down
void twindragon_metal_set_linear(
    void* ptr, uint32_t l, uint32_t proj_id,
    const uint8_t* data, size_t data_len,
    const uint16_t* scales_f16, size_t scales_len,
    const int8_t* signs, uint32_t has_rht,
    uint32_t rows, uint32_t cols,
    uint32_t num_blocks, uint32_t block_stride,
    uint32_t num_groups, uint32_t groups_per_block,
    uint32_t k_bits
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        MetalLinear m = upload_linear(
            ctx->device, data, data_len, scales_f16, scales_len, signs, has_rht,
            rows, cols, num_blocks, block_stride, num_groups, groups_per_block, k_bits
        );
        if (proj_id == 7u) {
            ctx->lm_head = m;
            return;
        }
        auto& layer = ctx->layers[l];
        switch (proj_id) {
            case 0: layer.q_proj = m; break;
            case 1: layer.k_proj = m; break;
            case 2: layer.v_proj = m; break;
            case 3: layer.o_proj = m; break;
            case 4: layer.gate_proj = m; break;
            case 5: layer.up_proj = m; break;
            case 6: layer.down_proj = m; break;
            case 8:
                layer.moe.has_shared_expert = true;
                layer.moe.shared_gate = m;
                break;
            case 9:
                layer.moe.has_shared_expert = true;
                layer.moe.shared_up = m;
                break;
            case 10:
                layer.moe.has_shared_expert = true;
                layer.moe.shared_down = m;
                break;
        }
    }
}

void twindragon_metal_set_moe_router(
    void* ptr, uint32_t l,
    const float* router_gate,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t moe_inter,
    uint32_t norm_topk_prob,
    const float* shared_expert_gate // nullable (length d)
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        auto& layer = ctx->layers[l];
        layer.is_moe = true;
        auto& moe = layer.moe;
        moe.router_gate = make_readonly(ctx->device, router_gate, size_t(num_experts) * ctx->d * sizeof(float));
        {
            const size_t n = size_t(num_experts) * ctx->d;
            std::vector<__fp16> rg16(n);
            for (size_t i = 0; i < n; ++i) rg16[i] = (__fp16)router_gate[i];
            moe.router_gate_f16 = make_readonly(ctx->device, rg16.data(), n * sizeof(__fp16));
        }
        moe.num_experts = num_experts;
        moe.top_k = top_k;
        moe.moe_inter = moe_inter;
        moe.norm_topk_prob = norm_topk_prob;
        moe.has_shared_gate = (shared_expert_gate != nullptr);
        moe.shared_expert_gate = shared_expert_gate
            ? make_readonly(ctx->device, shared_expert_gate, size_t(ctx->d) * sizeof(float))
            : nil;
        ctx->residency_dirty = true;
        ensure_moe_scratch(ctx, top_k, moe_inter, moe.has_shared_gate);
    }
}

// bank_id: 0=exp_gate, 1=exp_up, 2=exp_down
void twindragon_metal_set_moe_experts(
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
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        MetalExpertBank b{};
        b.data = make_readonly(ctx->device, data, data_len);
        b.w_scales = make_readonly(ctx->device, scales_f16, scales_len * sizeof(uint16_t));
        b.rht_signs = (has_rht && signs && signs_len > 0) ? make_readonly(ctx->device, signs, signs_len) : nil;
        b.rows = rows;
        b.cols = cols;
        b.num_blocks = num_blocks;
        b.block_stride = block_stride;
        b.num_groups = num_groups;
        b.groups_per_block = groups_per_block;
        b.k_bits = k_bits;
        b.has_rht = has_rht;
        b.data_stride = data_stride;
        b.scale_stride = scale_stride;
        b.signs_hash = (has_rht && signs && signs_len >= cols) ? hash_signs(signs, cols) : 14695981039346656037ULL;

        auto& moe = ctx->layers[l].moe;
        switch (bank_id) {
            case 0: moe.exp_gate = b; break;
            case 1: {
                // Interleave matching Gate + Up into ONE contiguous [g0,g1,u0,u1] row-pair bank
                // (1x peak RAM: releases separate gate buffer immediately!) so decode htwist_block_dot4
                // streams a single contiguous DRAM range per expert instead of 2 scattered buffers!
                if (moe.exp_gate.data != nil && moe.num_experts > 0u && (rows % 2u == 0u)
                    && moe.exp_gate.rows == rows && moe.exp_gate.cols == cols
                    && moe.exp_gate.num_blocks == num_blocks && moe.exp_gate.block_stride == block_stride
                    && moe.exp_gate.num_groups == num_groups && moe.exp_gate.groups_per_block == groups_per_block
                    && moe.exp_gate.k_bits == k_bits
                    && moe.exp_gate.data_stride == data_stride && moe.exp_gate.scale_stride == scale_stride
                    && data_len == size_t(moe.num_experts) * data_stride
                    && scales_len == size_t(moe.num_experts) * scale_stride) {
                    const size_t n_exp = moe.num_experts;
                    const size_t row_bytes = size_t(num_blocks) * block_stride;
                    const size_t pair_bytes = row_bytes * 2u;
                    const size_t pair_sc_bytes = size_t(num_groups) * 2u * sizeof(uint16_t);
                    const size_t n_pairs = rows / 2u;

                    id<MTLBuffer> gu_data = make_readonly(ctx->device, nullptr, data_len * 2u);
                    id<MTLBuffer> gu_sc   = make_readonly(ctx->device, nullptr, scales_len * 2u * sizeof(uint16_t));
                    const uint8_t* g_src = static_cast<const uint8_t*>(moe.exp_gate.data.contents);
                    const uint16_t* gs_src = static_cast<const uint16_t*>(moe.exp_gate.w_scales.contents);
                    uint8_t* dst = static_cast<uint8_t*>(gu_data.contents);
                    uint16_t* sdst = static_cast<uint16_t*>(gu_sc.contents);

                    for (size_t e = 0; e < n_exp; ++e) {
                        const uint8_t* ge = g_src + e * data_stride;
                        const uint8_t* ue = data  + e * data_stride;
                        uint8_t* de = dst + e * (size_t(data_stride) * 2u);
                        const uint16_t* gse = gs_src     + e * scale_stride;
                        const uint16_t* use = scales_f16 + e * scale_stride;
                        uint16_t* sde = sdst + e * (size_t(scale_stride) * 2u);
                        for (size_t rp = 0; rp < n_pairs; ++rp) {
                            memcpy(de + rp * pair_bytes * 2u,              ge + rp * pair_bytes, pair_bytes);
                            memcpy(de + rp * pair_bytes * 2u + pair_bytes, ue + rp * pair_bytes, pair_bytes);
                            memcpy(sde + rp * size_t(num_groups) * 4u,                         gse + rp * size_t(num_groups) * 2u, pair_sc_bytes);
                            memcpy(sde + rp * size_t(num_groups) * 4u + size_t(num_groups) * 2u, use + rp * size_t(num_groups) * 2u, pair_sc_bytes);
                        }
                    }
                    b.data = gu_data;
                    b.w_scales = gu_sc;
                    moe.exp_gate.data = gu_data;
                    moe.exp_gate.w_scales = gu_sc;
                    moe.exp_up = b;
                } else {
                    moe.exp_up = b;
                }
                break;
            }
            case 2: moe.exp_down = b; break;
        }
    }
}

static void encode_batch_pass(
    id<MTLComputeCommandEncoder> __strong& enc,
    TwindragonMetalCtx* ctx,
    const uint32_t* token_ids,
    id<MTLBuffer> tok_buf,
    size_t tok_offset,
    uint32_t batch,
    uint32_t start_pos,
    uint32_t compute_logits,
    uint32_t compute_argmax,
    id<MTLBuffer> argmax_out_buf,
    size_t argmax_out_offset,
    uint32_t verify_all = 0u,
    id<MTLCommandBuffer> __strong* cb_ptr = nullptr,
    MetalProf* prof = nullptr,
    uint32_t kv_offset = 0u,
    id<MTLBuffer> pos_buf = nil,
    size_t pos_offset = 0,
    id<MTLBuffer> slot_buf = nil,
    size_t slot_offset = 0,
    uint32_t slot_stride = 0u
) {
    auto prof_end = [&](int stage) {
        if (__builtin_expect(prof != nullptr, 0)) {
            [enc endEncoding];
            [*cb_ptr commit];
            prof->pending.push_back({stage, *cb_ptr});
            prof->flush_if_needed(32u);
            *cb_ptr = [ctx->queue commandBufferWithUnretainedReferences];
            enc = [*cb_ptr computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
    };
    if (token_ids != nullptr || tok_buf != nil) {
    // 0. Embed `batch` tokens on GPU (supports both CPU-provided token_ids and GPU-resident indirect token buffer!)
    if (ctx->embed_bf16 != nil) {
        [enc setComputePipelineState:ctx->pso_embed_bf16];
        [enc setBuffer:ctx->embed_bf16 offset:0 atIndex:0];
        [enc setBuffer:ctx->b_h offset:0 atIndex:1];
        [enc setBytes:&ctx->d length:sizeof(ctx->d) atIndex:2];
        if (tok_buf != nil) {
            [enc setBuffer:tok_buf offset:tok_offset atIndex:3];
        } else {
            [enc setBytes:token_ids length:batch * sizeof(uint32_t) atIndex:3];
        }
        uint32_t tgs_x = (ctx->d + 127u) / 128u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        EmbedHTwistParams ep {
            ctx->d, ctx->lm_head.num_blocks, ctx->lm_head.block_stride,
            ctx->lm_head.num_groups, ctx->lm_head.groups_per_block, ctx->lm_head.k_bits
        };
        [enc setComputePipelineState:ctx->pso_embed_htwist];
        [enc setBuffer:ctx->lm_head.data offset:0 atIndex:0];
        [enc setBuffer:ctx->lm_head.w_scales offset:0 atIndex:1];
        [enc setBuffer:ctx->b_h offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        if (tok_buf != nil) {
            [enc setBuffer:tok_buf offset:tok_offset atIndex:4];
        } else {
            [enc setBytes:token_ids length:batch * sizeof(uint32_t) atIndex:4];
        }
        uint32_t chunks = ctx->d / 4u;
        uint32_t tgs_x = (chunks + 127u) / 128u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    }
    prof_end(PROF_EMBED);

    const float inv_sqrt_hd = 1.0f / sqrtf(float(ctx->head_dim));
    const uint32_t qk_tgs = ctx->n_q_heads + ctx->n_kv_heads;

    // 1. All Transformer layers (concurrent Q/K/V and Gate/Up, fused norms/GQA/SwiGLU!)
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        const auto& layer = ctx->layers[l];

        bool k_shared = same_quant_input(layer.q_proj, layer.k_proj);
        bool v_shared = same_quant_input(layer.q_proj, layer.v_proj);

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_rmsnorm_quant_x(
            enc, ctx, ctx->b_h, 0, layer.input_norm, layer.q_proj,
            (k_shared && v_shared) ? 0u : 1u, batch
        );
        prof_end(PROF_NORMQ);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Concurrent Q, K, V projections!
        encode_linear_only(enc, ctx, layer.q_proj, ctx->b_q, 0u, batch);
        if (k_shared) {
            encode_linear_only(enc, ctx, layer.k_proj, ctx->b_k, 0u, batch);
        }
        if (v_shared) {
            encode_linear_only(enc, ctx, layer.v_proj, ctx->b_v, 0u, batch);
        }
        if (!k_shared) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_quant_x(enc, ctx, layer.k_proj, ctx->b_xnorm, batch);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_linear_only(enc, ctx, layer.k_proj, ctx->b_k, 0u, batch);
        }
        if (!v_shared) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_quant_x(enc, ctx, layer.v_proj, ctx->b_xnorm, batch);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_linear_only(enc, ctx, layer.v_proj, ctx->b_v, 0u, batch);
        }

        if (layer.q_bias != nil || layer.k_bias != nil || layer.v_bias != nil) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->pso_add_bias];
            if (layer.q_bias != nil) {
                uint32_t qd = ctx->n_q_heads * ctx->head_dim;
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_bias offset:0 atIndex:1];
                [enc setBytes:&qd length:sizeof(qd) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((qd + 255u) / 256u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (layer.k_bias != nil) {
                uint32_t kvd = ctx->n_kv_heads * ctx->head_dim;
                [enc setBuffer:ctx->b_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_bias offset:0 atIndex:1];
                [enc setBytes:&kvd length:sizeof(kvd) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((kvd + 255u) / 256u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (layer.v_bias != nil) {
                uint32_t kvd = ctx->n_kv_heads * ctx->head_dim;
                [enc setBuffer:ctx->b_v offset:0 atIndex:0];
                [enc setBuffer:layer.v_bias offset:0 atIndex:1];
                [enc setBytes:&kvd length:sizeof(kvd) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((kvd + 255u) / 256u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        prof_end(PROF_QKV);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const bool q_full = (layer.q_norm_len > ctx->head_dim);
        const bool k_full = (layer.k_norm_len > ctx->head_dim);
        const bool q_per_head = (layer.has_q_norm && !q_full);
        const bool k_per_head = (layer.has_k_norm && !k_full);
        if (pos_buf != nil) {
            if (q_full) {
                RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_q offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (k_full) {
                RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_k offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (q_full || k_full) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            QkRopeKvBatchedParams qbp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps,
                slot_stride, ctx->shared_prefix_len, ctx->kv_mode
            };
            if (ctx->kv_mode != 0u && ctx->head_dim == 128u) {
                [enc setComputePipelineState:ctx->pso_qk_rope_kv_quant_batched_hd128];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:ctx->b_k offset:0 atIndex:1];
                [enc setBuffer:ctx->b_v offset:0 atIndex:2];
                [enc setBuffer:layer.q_norm offset:0 atIndex:3];
                [enc setBuffer:layer.k_norm offset:0 atIndex:4];
                [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
                [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
                [enc setBuffer:layer.k_cache offset:0 atIndex:7];
                [enc setBuffer:layer.v_cache offset:0 atIndex:8];
                [enc setBuffer:layer.k_scales offset:0 atIndex:9];
                [enc setBuffer:layer.v_scales offset:0 atIndex:10];
                [enc setBuffer:pos_buf offset:pos_offset atIndex:11];
                [enc setBuffer:slot_buf offset:slot_offset atIndex:12];
                [enc setBytes:&qbp length:sizeof(qbp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:ctx->pso_qk_rope_kv_batched];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:ctx->b_k offset:0 atIndex:1];
                [enc setBuffer:ctx->b_v offset:0 atIndex:2];
                [enc setBuffer:layer.q_norm offset:0 atIndex:3];
                [enc setBuffer:layer.k_norm offset:0 atIndex:4];
                [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
                [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
                [enc setBuffer:layer.k_cache offset:0 atIndex:7];
                [enc setBuffer:layer.v_cache offset:0 atIndex:8];
                [enc setBuffer:pos_buf offset:pos_offset atIndex:9];
                [enc setBuffer:slot_buf offset:slot_offset atIndex:10];
                [enc setBytes:&qbp length:sizeof(qbp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else if (ctx->kv_mode != 0u && ctx->head_dim == 128u) {
            if (q_full) {
                RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_q offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (k_full) {
                RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_k offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (q_full || k_full) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            QkRopeKvQuantParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, start_pos,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps, ctx->kv_mode, kv_offset
            };
            [enc setComputePipelineState:ctx->pso_qk_rope_kv_quant_hd128];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:layer.q_norm offset:0 atIndex:3];
            [enc setBuffer:layer.k_norm offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:layer.k_cache offset:0 atIndex:7];
            [enc setBuffer:layer.v_cache offset:0 atIndex:8];
            [enc setBuffer:layer.k_scales offset:0 atIndex:9];
            [enc setBuffer:layer.v_scales offset:0 atIndex:10];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (!q_full && !k_full) {
            QkRopeKvParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps, kv_offset
            };
            [enc setComputePipelineState:ctx->pso_qk_rope_kv];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:layer.q_norm offset:0 atIndex:3];
            [enc setBuffer:layer.k_norm offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:layer.k_cache offset:0 atIndex:7];
            [enc setBuffer:layer.v_cache offset:0 atIndex:8];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (!q_per_head && !k_per_head) {
            // Fused full-vector QK-Norm (OLMoE-style len == q_dim / kv_dim) + RoPE + FP16 KV write
            QkRopeKvParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos,
                q_full ? 1u : 0u, k_full ? 1u : 0u, ctx->eps, kv_offset
            };
            [enc setComputePipelineState:ctx->pso_qk_full_rope_kv];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:layer.q_norm offset:0 atIndex:3];
            [enc setBuffer:layer.k_norm offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:layer.k_cache offset:0 atIndex:7];
            [enc setBuffer:layer.v_cache offset:0 atIndex:8];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Mixed full-vector + per-head fallback
            if (q_full) {
                RmsNormParams np { ctx->n_q_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_q offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (k_full) {
                RmsNormParams np { ctx->n_kv_heads * ctx->head_dim, ctx->eps };
                [enc setComputePipelineState:ctx->pso_rmsnorm];
                [enc setBuffer:ctx->b_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_norm offset:0 atIndex:1];
                [enc setBuffer:ctx->b_k offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            QkRopeKvParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos,
                q_per_head ? 1u : 0u, k_per_head ? 1u : 0u, ctx->eps, kv_offset
            };
            [enc setComputePipelineState:ctx->pso_qk_rope_kv];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:layer.q_norm offset:0 atIndex:3];
            [enc setBuffer:layer.k_norm offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:layer.k_cache offset:0 atIndex:7];
            [enc setBuffer:layer.v_cache offset:0 atIndex:8];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        prof_end(PROF_ROPE);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const uint32_t gqa_group = ctx->n_q_heads / ctx->n_kv_heads;
        if (pos_buf != nil) {
            id<MTLBuffer> k_sc_buf = (layer.k_scales != nil) ? layer.k_scales : ctx->dummy_buf;
            id<MTLBuffer> v_sc_buf = (layer.v_scales != nil) ? layer.v_scales : ctx->dummy_buf;
            if (ctx->shared_prefix_len > 0u && ctx->head_dim == 128u) {
                uint32_t n_splits = calc_cascade_prefix_splits(ctx, batch, ctx->shared_prefix_len);
                uint32_t q_tiles = (batch * gqa_group + 31u) / 32u;
                CascadePrefixParams cpp {
                    ctx->n_q_heads, ctx->n_kv_heads, ctx->shared_prefix_len, batch,
                    n_splits, inv_sqrt_hd, ctx->kv_mode
                };
                [enc setComputePipelineState:ctx->pso_gqa_cascade_prefix_mma_s1];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:k_sc_buf offset:0 atIndex:3];
                [enc setBuffer:v_sc_buf offset:0 atIndex:4];
                [enc setBuffer:ctx->b_cas_part_m offset:0 atIndex:5];
                [enc setBuffer:ctx->b_cas_part_l offset:0 atIndex:6];
                [enc setBuffer:ctx->b_cas_part_o offset:0 atIndex:7];
                [enc setBytes:&cpp length:sizeof(cpp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_kv_heads, n_splits, q_tiles)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                CascadeSuffixParams csp {
                    ctx->n_q_heads, ctx->n_kv_heads, ctx->shared_prefix_len, n_splits,
                    slot_stride, inv_sqrt_hd,
                    (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax, ctx->kv_mode
                };
                [enc setComputePipelineState:ctx->pso_gqa_cascade_suffix_merge_s2];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:k_sc_buf offset:0 atIndex:3];
                [enc setBuffer:v_sc_buf offset:0 atIndex:4];
                [enc setBuffer:ctx->b_cas_part_m offset:0 atIndex:5];
                [enc setBuffer:ctx->b_cas_part_l offset:0 atIndex:6];
                [enc setBuffer:ctx->b_cas_part_o offset:0 atIndex:7];
                [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:8];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:9];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:10];
                [enc setBuffer:pos_buf offset:pos_offset atIndex:11];
                [enc setBuffer:slot_buf offset:slot_offset atIndex:12];
                [enc setBytes:&csp length:sizeof(csp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (ctx->head_dim == 128u && gqa_group >= 1u && gqa_group <= 16u) {
                GqaBatchedParams gbp {
                    ctx->n_q_heads, ctx->n_kv_heads, inv_sqrt_hd, slot_stride,
                    (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.o_proj.num_groups, layer.o_proj.has_rht, ctx->act_qmax, ctx->kv_mode
                };
                [enc setComputePipelineState:ctx->pso_gqa_batched_grouped_hd128];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:k_sc_buf offset:0 atIndex:3];
                [enc setBuffer:v_sc_buf offset:0 atIndex:4];
                [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:5];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:6];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:7];
                [enc setBuffer:pos_buf offset:pos_offset atIndex:8];
                [enc setBuffer:slot_buf offset:slot_offset atIndex:9];
                [enc setBytes:&gbp length:sizeof(gbp) atIndex:10];
                [enc setThreadgroupMemoryLength:size_t(gqa_group) * 2u * 32u * 8u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_kv_heads, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(gqa_group * 32u, 1, 1)];
            } else {
                GqaAttnParams ap { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, 0u, inv_sqrt_hd, slot_stride };
                [enc setComputePipelineState:ctx->pso_gqa_batched_generic_f16];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:ctx->b_attn offset:0 atIndex:3];
                [enc setBuffer:pos_buf offset:pos_offset atIndex:4];
                [enc setBuffer:slot_buf offset:slot_offset atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_quant_x(enc, ctx, layer.o_proj, ctx->b_attn, batch);
            }
        } else if (ctx->kv_mode != 0u && ctx->head_dim == 128u) {
            if (batch >= 16u) {
                FlashAttnPrefillParams fap {
                    ctx->n_q_heads,
                    ctx->n_kv_heads,
                    start_pos,
                    batch,
                    inv_sqrt_hd,
                    (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.o_proj.num_groups,
                    layer.o_proj.has_rht,
                    ctx->act_qmax,
                    ctx->kv_mode,
                    kv_offset
                };
                [enc setComputePipelineState:ctx->pso_flash_attn_prefill_quant_hd128];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:layer.k_scales offset:0 atIndex:3];
                [enc setBuffer:layer.v_scales offset:0 atIndex:4];
                [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:5];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:6];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:7];
                [enc setBytes:&fap length:sizeof(fap) atIndex:8];
                uint32_t q_tiles = (batch + 31u) / 32u;
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, q_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (batch == 1u && kv_offset == 0u && gqa_group >= 4u && gqa_group <= 16u && start_pos >= 128u) {
                uint32_t n_splits = (start_pos >= 4096u) ? 32u : ((start_pos >= 1024u) ? 20u : ((start_pos >= 256u) ? 10u : 4u));
                GqaSplitKParams gsp {
                    ctx->n_q_heads,
                    ctx->n_kv_heads,
                    start_pos,
                    inv_sqrt_hd,
                    n_splits,
                    (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.o_proj.num_groups,
                    layer.o_proj.has_rht,
                    ctx->act_qmax,
                    ctx->kv_mode
                };
                [enc setComputePipelineState:ctx->pso_gqa_quant_splitk_s1];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:layer.k_scales offset:0 atIndex:3];
                [enc setBuffer:layer.v_scales offset:0 atIndex:4];
                [enc setBuffer:ctx->b_gqa_part_m offset:0 atIndex:5];
                [enc setBuffer:ctx->b_gqa_part_l offset:0 atIndex:6];
                [enc setBuffer:ctx->b_gqa_part_o offset:0 atIndex:7];
                [enc setBytes:&gsp length:sizeof(gsp) atIndex:8];
                [enc setThreadgroupMemoryLength:size_t(gqa_group) * 2u * 32u * 8u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_kv_heads, n_splits, 1)
                    threadsPerThreadgroup:MTLSizeMake(gqa_group * 32u, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx->pso_gqa_splitk_s2];
                [enc setBuffer:ctx->b_gqa_part_m offset:0 atIndex:0];
                [enc setBuffer:ctx->b_gqa_part_l offset:0 atIndex:1];
                [enc setBuffer:ctx->b_gqa_part_o offset:0 atIndex:2];
                [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:3];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                [enc setBytes:&gsp length:sizeof(gsp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                GqaQuantParams gqp {
                    ctx->n_q_heads,
                    ctx->n_kv_heads,
                    start_pos,
                    inv_sqrt_hd,
                    (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.o_proj.num_groups,
                    layer.o_proj.has_rht,
                    ctx->act_qmax,
                    ctx->kv_mode,
                    kv_offset
                };
                [enc setComputePipelineState:ctx->pso_gqa_quant_hd128];
                [enc setBuffer:ctx->b_q offset:0 atIndex:0];
                [enc setBuffer:layer.k_cache offset:0 atIndex:1];
                [enc setBuffer:layer.v_cache offset:0 atIndex:2];
                [enc setBuffer:layer.k_scales offset:0 atIndex:3];
                [enc setBuffer:layer.v_scales offset:0 atIndex:4];
                [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:5];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:6];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:7];
                [enc setBytes:&gqp length:sizeof(gqp) atIndex:8];
                uint32_t max_pos = start_pos + batch - 1u;
                uint32_t gqa_threads = (batch == 1u)
                    ? ((max_pos >= 256u) ? 512u : ((max_pos >= 64u) ? 256u : ((max_pos >= 16u) ? 128u : 32u)))
                    : ((max_pos >= 64u) ? 128u : 32u);
                [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(gqa_threads, 1, 1)];
            }
        } else if (batch >= 16u && ctx->head_dim == 128u) {
            // Lossless FlashAttention-2 simdgroup_matrix prefill (BQ=32, BK=32, D=128) + fused RHT-64 + A8 quant!
            FlashAttnPrefillParams fap {
                ctx->n_q_heads,
                ctx->n_kv_heads,
                start_pos,
                batch,
                inv_sqrt_hd,
                (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                layer.o_proj.num_groups,
                layer.o_proj.has_rht,
                ctx->act_qmax,
                0u,
                kv_offset
            };
            [enc setComputePipelineState:ctx->pso_flash_attn_prefill_hd128];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:layer.k_cache offset:0 atIndex:1];
            [enc setBuffer:layer.v_cache offset:0 atIndex:2];
            [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
            [enc setBytes:&fap length:sizeof(fap) atIndex:6];
            uint32_t q_tiles = (batch + 31u) / 32u;
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, q_tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (batch == 1u && kv_offset == 0u && ctx->head_dim == 128u && gqa_group >= 4u && gqa_group <= 16u && start_pos >= 128u) {
            uint32_t n_splits = (start_pos >= 4096u) ? 32u : ((start_pos >= 1024u) ? 20u : ((start_pos >= 256u) ? 10u : 4u));
            GqaSplitKParams gsp {
                ctx->n_q_heads,
                ctx->n_kv_heads,
                start_pos,
                inv_sqrt_hd,
                n_splits,
                (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                layer.o_proj.num_groups,
                layer.o_proj.has_rht,
                ctx->act_qmax,
                0u
            };
            [enc setComputePipelineState:ctx->pso_gqa_splitk_s1];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:layer.k_cache offset:0 atIndex:1];
            [enc setBuffer:layer.v_cache offset:0 atIndex:2];
            [enc setBuffer:ctx->b_gqa_part_m offset:0 atIndex:3];
            [enc setBuffer:ctx->b_gqa_part_l offset:0 atIndex:4];
            [enc setBuffer:ctx->b_gqa_part_o offset:0 atIndex:5];
            [enc setBytes:&gsp length:sizeof(gsp) atIndex:6];
            [enc setThreadgroupMemoryLength:size_t(gqa_group) * 2u * 32u * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_kv_heads, n_splits, 1)
                threadsPerThreadgroup:MTLSizeMake(gqa_group * 32u, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->pso_gqa_splitk_s2];
            [enc setBuffer:ctx->b_gqa_part_m offset:0 atIndex:0];
            [enc setBuffer:ctx->b_gqa_part_l offset:0 atIndex:1];
            [enc setBuffer:ctx->b_gqa_part_o offset:0 atIndex:2];
            [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
            [enc setBytes:&gsp length:sizeof(gsp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (ctx->head_dim == 128u) {
            // Fused Zero-Barrier GQA + RHT-64 + A8 Quant directly into b_xq8 / b_xsc!
            GqaFusedQuantParams gfp {
                ctx->n_q_heads,
                ctx->n_kv_heads,
                start_pos,
                inv_sqrt_hd,
                (layer.o_proj.groups_per_block == 8u) ? 32u : 128u,
                layer.o_proj.num_groups,
                layer.o_proj.has_rht,
                ctx->act_qmax,
                kv_offset
            };
            [enc setComputePipelineState:ctx->pso_gqa_fused_hd128];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:layer.k_cache offset:0 atIndex:1];
            [enc setBuffer:layer.v_cache offset:0 atIndex:2];
            [enc setBuffer:(layer.o_proj.has_rht ? layer.o_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
            [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
            [enc setBytes:&gfp length:sizeof(gfp) atIndex:6];
            uint32_t max_pos = start_pos + batch - 1u;
            uint32_t gqa_threads = (batch == 1u)
                ? ((max_pos >= 256u) ? 512u : ((max_pos >= 64u) ? 256u : ((max_pos >= 16u) ? 128u : 32u)))
                : ((max_pos >= 64u) ? 128u : 32u);
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(gqa_threads, 1, 1)];
        } else {
            GqaAttnParams ap { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, start_pos, inv_sqrt_hd, kv_offset };
            [enc setComputePipelineState:ctx->pso_gqa];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:layer.k_cache offset:0 atIndex:1];
            [enc setBuffer:layer.v_cache offset:0 atIndex:2];
            [enc setBuffer:ctx->b_attn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_quant_x(enc, ctx, layer.o_proj, ctx->b_attn, batch);
        }

        prof_end(PROF_ATTN);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_linear_only(enc, ctx, layer.o_proj, ctx->b_h, 1u, batch);
        prof_end(PROF_OPROJ);

        if (!layer.is_moe) {
            bool up_shared = same_quant_input(layer.gate_proj, layer.up_proj);

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_rmsnorm_quant_x(
                enc, ctx, ctx->b_h, 0, layer.post_attn_norm, layer.gate_proj,
                up_shared ? 0u : 1u, batch
            );
            prof_end(PROF_ROUTER);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool can_fuse_dense_gu = (batch >= 33u && up_shared
                && layer.gate_proj.k_bits == layer.up_proj.k_bits
                && layer.gate_proj.groups_per_block == layer.up_proj.groups_per_block
                && layer.gate_proj.rows == layer.up_proj.rows
                && layer.gate_proj.num_blocks == layer.up_proj.num_blocks);

            if (can_fuse_dense_gu) {
                uint32_t kb_gu = k_bits_slot(layer.gate_proj.k_bits);
                HTwistMatvecParams mp {
                    layer.gate_proj.rows,
                    layer.gate_proj.num_blocks,
                    layer.gate_proj.block_stride,
                    layer.gate_proj.num_groups,
                    layer.gate_proj.groups_per_block,
                    0u,
                    batch
                };
                uint32_t tgs_x = (layer.gate_proj.rows + 31u) / 32u;
                uint32_t tgs_y = (batch + 63u) / 64u;
                [enc setComputePipelineState:ctx->pso_dense_gu_silu[kb_gu]];
                [enc setBuffer:layer.gate_proj.data offset:0 atIndex:0];
                [enc setBuffer:layer.gate_proj.w_scales offset:0 atIndex:1];
                [enc setBuffer:layer.up_proj.data offset:0 atIndex:2];
                [enc setBuffer:layer.up_proj.w_scales offset:0 atIndex:3];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                [enc setBuffer:ctx->b_gate offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                bind_f600_lut(enc, layer.gate_proj.k_bits);
                [enc dispatchThreadgroups:MTLSizeMake(tgs_x, tgs_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_quant_x(enc, ctx, layer.down_proj, ctx->b_gate, batch);
            } else {
                // Concurrent Gate & Up projections!
                encode_linear_only(enc, ctx, layer.gate_proj, ctx->b_gate, 0u, batch);
                if (up_shared) {
                    encode_linear_only(enc, ctx, layer.up_proj, ctx->b_up, 0u, batch);
                } else {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_quant_x(enc, ctx, layer.up_proj, ctx->b_xnorm, batch);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_linear_only(enc, ctx, layer.up_proj, ctx->b_up, 0u, batch);
                }

                // Zero-barrier Fused SwiGLU + RHT-64 + A8 Quant directly into b_xq8 / b_xsc!
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                RhtQuantParams swp {
                    layer.down_proj.cols,
                    (layer.down_proj.groups_per_block == 8u) ? 32u : 128u,
                    layer.down_proj.num_groups,
                    layer.down_proj.has_rht,
                    ctx->act_qmax
                };
                [enc setComputePipelineState:ctx->pso_swiglu_rht_quant];
                [enc setBuffer:ctx->b_gate offset:0 atIndex:0];
                [enc setBuffer:ctx->b_up offset:0 atIndex:1];
                [enc setBuffer:(layer.down_proj.has_rht ? layer.down_proj.rht_signs : ctx->dummy_buf) offset:0 atIndex:2];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:3];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:4];
                [enc setBytes:&swp length:sizeof(swp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(layer.down_proj.cols / 128u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_linear_only(enc, ctx, layer.down_proj, ctx->b_h, 1u, batch);
            prof_end(PROF_MOE_DN);
        } else {
            const auto& moe = layer.moe;
            const uint32_t eff_top_k = (ctx->moe_top_k_override > 0u && ctx->moe_top_k_override < moe.top_k)
                ? ctx->moe_top_k_override
                : moe.top_k;
            const uint32_t pairs = batch * eff_top_k;
            const float eff_top_p = ctx->moe_top_p;
            const uint32_t eff_min_k = (ctx->moe_min_k > 0u) ? ctx->moe_min_k : 1u;

            // 1+2. Post-Attn RMSNorm + RHT-64 + A8 Quant + MoE Router Top-K:
            //      - Decode / small batch (batch < 16): run 128-TG parallel router matvec across ALL
            //        GPU cores CONCURRENTLY with rmsnorm_rht64_quant_x (eliminates 30x 1-core bottleneck!),
            //        then lightweight 512B softmax+topk!
            //      - Prefill (batch >= 16): batch tokens already saturate GPU cores -> use single-dispatch
            //        fused rmsnorm_rht64_quant_moe_router (zero extra barrier!).
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (batch <= 32u && moe.num_experts <= 256u) {
                encode_rmsnorm_quant_x_raw(
                    enc, ctx, ctx->b_h, 0, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs,
                    moe.has_shared_expert ? 1u : 0u, batch
                );
                // CONCURRENT with rmsnorm_rht64_quant_x (both read b_h + post_attn_norm from L2!):
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                [enc setComputePipelineState:ctx->pso_moe_router_matvec_h];
                [enc setBuffer:ctx->b_h offset:0 atIndex:0];
                [enc setBuffer:layer.post_attn_norm offset:0 atIndex:1];
                [enc setBuffer:moe.router_gate_f16 offset:0 atIndex:2];
                [enc setBuffer:ctx->b_router_logits offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc setBytes:&ctx->eps length:sizeof(ctx->eps) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(moe.num_experts, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx->pso_moe_router_topk_logits];
                [enc setBuffer:ctx->b_router_logits offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                uint32_t topk_threads = (moe.num_experts <= 128u) ? 32u : 256u;
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(topk_threads, 1, 1)];
            } else if (batch > 32u && moe.num_experts <= 256u && (ctx->d % 32u == 0u)) {
                // Batched Prefill: fast zero-SRAM rmsnorm+quant + simdgroup_matrix Router GEMM (~5-10x faster!) + zero-barrier Top-K!
                encode_rmsnorm_quant_x_raw(
                    enc, ctx, ctx->b_h, 0, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs,
                    1u, batch
                );
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                RouterGemmParams rgp { ctx->d, moe.num_experts, batch };
                [enc setComputePipelineState:ctx->pso_moe_router_gemm_f16];
                [enc setBuffer:ctx->b_xnorm offset:0 atIndex:0];
                [enc setBuffer:moe.router_gate_f16 offset:0 atIndex:1];
                [enc setBuffer:ctx->b_router_logits offset:0 atIndex:2];
                [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((moe.num_experts + 15u) / 16u, (batch + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                [enc setComputePipelineState:ctx->pso_moe_router_topk_logits];
                [enc setBuffer:ctx->b_router_logits offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                uint32_t topk_threads = (moe.num_experts <= 128u) ? 32u : 256u;
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(topk_threads, 1, 1)];
            } else if (ctx->d <= 4096u && moe.num_experts <= 256u) {
                FusedRmsRhtMoeRouterParams frp {
                    ctx->d,
                    ctx->eps,
                    (moe.exp_gate.groups_per_block == 8u) ? 32u : 128u,
                    moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht,
                    ctx->act_qmax,
                    moe.has_shared_expert ? 1u : 0u,
                    moe.num_experts,
                    eff_top_k,
                    moe.norm_topk_prob,
                    eff_top_p,
                    eff_min_k
                };
                [enc setComputePipelineState:ctx->pso_rmsnorm_moe_router];
                [enc setBuffer:ctx->b_h offset:0 atIndex:0];
                [enc setBuffer:layer.post_attn_norm offset:0 atIndex:1];
                [enc setBuffer:(moe.exp_gate.has_rht ? moe.exp_gate.rht_signs : ctx->dummy_buf) offset:0 atIndex:2];
                [enc setBuffer:moe.router_gate offset:0 atIndex:3];
                [enc setBuffer:ctx->b_xnorm offset:0 atIndex:4];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:5];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:6];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:7];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:8];
                [enc setBytes:&frp length:sizeof(frp) atIndex:9];
                [enc setThreadgroupMemoryLength:size_t(ctx->d) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_rmsnorm_quant_x_raw(
                    enc, ctx, ctx->b_h, 0, layer.post_attn_norm,
                    moe.exp_gate.groups_per_block, moe.exp_gate.num_groups,
                    moe.exp_gate.has_rht, moe.exp_gate.rht_signs,
                    1u, batch
                );

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MoeRouterParams rp { ctx->d, moe.num_experts, eff_top_k, moe.norm_topk_prob, eff_top_p, eff_min_k };
                [enc setComputePipelineState:ctx->pso_moe_router];
                [enc setBuffer:ctx->b_xnorm offset:0 atIndex:0];
                [enc setBuffer:moe.router_gate offset:0 atIndex:1];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:2];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            prof_end(PROF_ROUTER);

            // 3. Active-Expert Gate & Up projections
            //    - Prefill (batch >= 9): expert-grouped hardware simdgroup_matrix GEMM!
            //    - Small batch / Speculative Verify (batch = 2..8, >= moe_matmat_min_batch):
            //      expert-deduplicated streaming small-batch matvec (reads each unique expert ONCE!).
            //    - Decode (batch == 1): zero-overhead streaming 3D matvec.
            uint32_t kb_g = k_bits_slot(moe.exp_gate.k_bits);
            uint32_t kb_u = k_bits_slot(moe.exp_up.k_bits);
            const bool fused_gu = (kb_g == kb_u)
                && (moe.exp_gate.groups_per_block == moe.exp_up.groups_per_block)
                && (moe.exp_gate.data_stride == moe.exp_up.data_stride)
                && (moe.exp_gate.scale_stride == moe.exp_up.scale_stride);
            const bool use_moe_dedup  = false;
            const bool use_moe_matmat = (batch >= 8u && moe.num_experts <= 256u);
            const bool use_moe_fused_gu = (use_moe_matmat && fused_gu);
            const uint32_t moe_tile_bn = (pairs > moe.num_experts * 48u) ? 64u : ((pairs > moe.num_experts * 16u) ? 32u : 16u);

            uint32_t dedup_max_exp = (pairs < moe.num_experts) ? pairs : moe.num_experts;
            if (verify_all != 0u && ctx->moe_spec_budget > 0u && ctx->moe_spec_budget < dedup_max_exp) {
                dedup_max_exp = ctx->moe_spec_budget;
            }

            if (use_moe_dedup) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t budget = (verify_all != 0u) ? ctx->moe_spec_budget : 0u;
                MoeBucketParams bp { pairs, moe.num_experts, budget, 0u, 0u, 0u };
                [enc setComputePipelineState:ctx->pso_moe_bucket];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:2];
                [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:3];
                [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:4];
                [enc setBuffer:ctx->b_active_experts offset:0 atIndex:5];
                [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:6];
                [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:7];
                [enc setBuffer:ctx->b_moe_indirect offset:0 atIndex:8];
                [enc setBytes:&bp length:sizeof(bp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t gu_tgs_x = (moe.moe_inter + 3u) / 4u;
                HTwistMoeGateUpParams gup {
                    moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                    moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                    moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k
                };
                [enc setComputePipelineState:ctx->pso_moe_gate_up_dedup[kb_g]];
                [enc setBuffer:moe.exp_gate.data offset:0 atIndex:0];
                [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:1];
                [enc setBuffer:moe.exp_up.data offset:0 atIndex:2];
                [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:3];
                [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:6];
                [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:7];
                [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:8];
                [enc setBuffer:ctx->b_active_experts offset:0 atIndex:9];
                [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:10];
                [enc setBuffer:ctx->b_moe_up offset:0 atIndex:11];
                [enc setBytes:&gup length:sizeof(gup) atIndex:12];
                bind_f600_lut(enc, moe.exp_gate.k_bits);
                [enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, 1, dedup_max_exp)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (use_moe_matmat) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t budget = (verify_all != 0u) ? ctx->moe_spec_budget : 0u;
                const bool gu_is_32m = (moe_tile_bn == 64u) || (moe_tile_bn == 32u && use_moe_fused_gu);
                const bool dn_is_32m = (moe_tile_bn == 64u);
                uint32_t gu_mtgs_x = gu_is_32m
                    ? ((moe.moe_inter + 31u) / 32u)
                    : ((moe.moe_inter + 63u) / 64u);
                uint32_t dn_mtgs_x = dn_is_32m
                    ? ((ctx->d + 31u) / 32u)
                    : ((ctx->d + 63u) / 64u);
                MoeBucketParams bp { pairs, moe.num_experts, budget, moe_tile_bn, gu_mtgs_x, dn_mtgs_x };
                [enc setComputePipelineState:ctx->pso_moe_bucket];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:2];
                [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:3];
                [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:4];
                [enc setBuffer:ctx->b_active_experts offset:0 atIndex:5];
                [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:6];
                [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:7];
                [enc setBuffer:ctx->b_moe_indirect offset:0 atIndex:8];
                [enc setBytes:&bp length:sizeof(bp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                prof_end(PROF_BUCKET);

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                bool gu_ilv = (moe.exp_gate.data == moe.exp_up.data);
                if (use_moe_fused_gu) {
                    // Compact indirect Fused Gate+Up+SwiGLU (ZERO empty TGs, 1x X read, 0 b_moe_up writes!)
                    HTwistMoeMatmatParams gup {
                        moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k, gu_ilv ? 2u : 0u
                    };
                    id<MTLComputePipelineState> gu_pso = (moe_tile_bn == 16u)
                        ? ctx->pso_moe_gu_silu_64x16[kb_g]
                        : ((moe_tile_bn == 64u)
                            ? ctx->pso_moe_gu_silu_32x64[kb_g]
                            : ctx->pso_moe_gu_silu_32x32[kb_g]);
                    [enc setComputePipelineState:gu_pso];
                    [enc setBuffer:moe.exp_gate.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:1];
                    [enc setBuffer:moe.exp_up.data offset:0 atIndex:2];
                    [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:8];
                    [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:9];
                    [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:10];
                    [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:11];
                    [enc setBytes:&gup length:sizeof(gup) atIndex:12];
                    bind_f600_lut(enc, moe.exp_gate.k_bits);
                    [enc dispatchThreadgroupsWithIndirectBuffer:ctx->b_moe_indirect
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    // Mixed-K fallback: concurrent indirect Gate & Up GEMMs
                    HTwistMoeMatmatParams gp {
                        moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k, gu_ilv ? 2u : 0u
                    };
                    id<MTLComputePipelineState> g_pso = (moe_tile_bn == 16u)
                        ? ctx->pso_moe_matmat_64x16[kb_g]
                        : ((moe_tile_bn == 64u) ? ctx->pso_moe_matmat_32x64[kb_g] : ctx->pso_moe_matmat[kb_g]);
                    [enc setComputePipelineState:g_pso];
                    [enc setBuffer:moe.exp_gate.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:1];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:8];
                    [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:9];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                    bind_f600_lut(enc, moe.exp_gate.k_bits);
                    [enc dispatchThreadgroupsWithIndirectBuffer:ctx->b_moe_indirect
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    HTwistMoeMatmatParams up {
                        moe.exp_up.rows, moe.exp_up.num_blocks, moe.exp_up.block_stride,
                        moe.exp_up.num_groups, moe.exp_up.groups_per_block,
                        moe.exp_up.data_stride, moe.exp_up.scale_stride, eff_top_k, gu_ilv ? 4u : 0u
                    };
                    id<MTLComputePipelineState> u_pso = (moe_tile_bn == 16u)
                        ? ctx->pso_moe_matmat_64x16[kb_u]
                        : ((moe_tile_bn == 64u) ? ctx->pso_moe_matmat_32x64[kb_u] : ctx->pso_moe_matmat[kb_u]);
                    [enc setComputePipelineState:u_pso];
                    [enc setBuffer:moe.exp_up.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:1];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:8];
                    [enc setBuffer:ctx->b_moe_up offset:0 atIndex:9];
                    [enc setBytes:&up length:sizeof(up) atIndex:10];
                    bind_f600_lut(enc, moe.exp_up.k_bits);
                    [enc dispatchThreadgroupsWithIndirectBuffer:ctx->b_moe_indirect
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                if (verify_all != 0u && ctx->moe_spec_budget > 0u && moe.num_experts <= 256u) {
                    // Opt-in MoE-Spec budget pruning on the fast streaming matvec path!
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    MoeBucketParams bp { pairs, moe.num_experts, ctx->moe_spec_budget, 0u, 0u, 0u };
                    [enc setComputePipelineState:ctx->pso_moe_bucket];
                    [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:1];
                    [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:2];
                    [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_active_experts offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_moe_indirect offset:0 atIndex:8];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t gu_tgs_x = (moe.moe_inter + 3u) / 4u;
                if (fused_gu) {
                    HTwistMoeGateUpParams gup {
                        moe.exp_gate.rows,
                        moe.exp_gate.num_blocks,
                        moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups,
                        moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride,
                        moe.exp_gate.scale_stride,
                        eff_top_k
                    };
                    [enc setComputePipelineState:ctx->pso_moe_gate_up[kb_g]];
                    [enc setBuffer:moe.exp_gate.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:1];
                    [enc setBuffer:moe.exp_up.data offset:0 atIndex:2];
                    [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_moe_up offset:0 atIndex:8];
                    [enc setBytes:&gup length:sizeof(gup) atIndex:9];
                    bind_f600_lut(enc, moe.exp_gate.k_bits);
                    [enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, 1, pairs)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    HTwistMoeGateUpParams gp {
                        moe.exp_gate.rows, moe.exp_gate.num_blocks, moe.exp_gate.block_stride,
                        moe.exp_gate.num_groups, moe.exp_gate.groups_per_block,
                        moe.exp_gate.data_stride, moe.exp_gate.scale_stride, eff_top_k
                    };
                    [enc setComputePipelineState:ctx->pso_moe_gate_up[kb_g]];
                    [enc setBuffer:moe.exp_gate.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:1];
                    [enc setBuffer:moe.exp_gate.data offset:0 atIndex:2];
                    [enc setBuffer:moe.exp_gate.w_scales offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    bind_f600_lut(enc, moe.exp_gate.k_bits);
                    [enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, 1, pairs)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    HTwistMoeGateUpParams up {
                        moe.exp_up.rows, moe.exp_up.num_blocks, moe.exp_up.block_stride,
                        moe.exp_up.num_groups, moe.exp_up.groups_per_block,
                        moe.exp_up.data_stride, moe.exp_up.scale_stride, eff_top_k
                    };
                    [enc setComputePipelineState:ctx->pso_moe_gate_up[kb_u]];
                    [enc setBuffer:moe.exp_up.data offset:0 atIndex:0];
                    [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:1];
                    [enc setBuffer:moe.exp_up.data offset:0 atIndex:2];
                    [enc setBuffer:moe.exp_up.w_scales offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:6];
                    [enc setBuffer:ctx->b_moe_up offset:0 atIndex:7];
                    [enc setBuffer:ctx->b_moe_up offset:0 atIndex:8];
                    [enc setBytes:&up length:sizeof(up) atIndex:9];
                    bind_f600_lut(enc, moe.exp_up.k_bits);
                    [enc dispatchThreadgroups:MTLSizeMake(gu_tgs_x, 1, pairs)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }

            // 4. Zero-Barrier Per-Expert RHT-64 + A8 Quantization (+ SwiGLU if not already fused!)
            prof_end(PROF_MOE_GU);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            MoeSwiGluQuantParams msp {
                moe.exp_down.cols,
                (moe.exp_down.groups_per_block == 8u) ? 32u : 128u,
                moe.exp_down.num_groups,
                moe.exp_down.has_rht,
                ctx->act_qmax
            };
            if (use_moe_fused_gu) {
                [enc setComputePipelineState:ctx->pso_moe_rht_quant];
                [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:0];
                [enc setBuffer:(moe.exp_down.has_rht ? moe.exp_down.rht_signs : ctx->dummy_buf) offset:0 atIndex:1];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:2];
                [enc setBuffer:ctx->b_moe_xq8 offset:0 atIndex:3];
                [enc setBuffer:ctx->b_moe_xsc offset:0 atIndex:4];
                [enc setBytes:&msp length:sizeof(msp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(moe.exp_down.cols / 128u, pairs, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:ctx->pso_moe_swiglu_quant];
                [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:0];
                [enc setBuffer:ctx->b_moe_up offset:0 atIndex:1];
                [enc setBuffer:(moe.exp_down.has_rht ? moe.exp_down.rht_signs : ctx->dummy_buf) offset:0 atIndex:2];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:3];
                [enc setBuffer:ctx->b_moe_xq8 offset:0 atIndex:4];
                [enc setBuffer:ctx->b_moe_xsc offset:0 atIndex:5];
                [enc setBytes:&msp length:sizeof(msp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(moe.exp_down.cols / 128u, pairs, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 5. Active-Expert Down projection + Weighted Residual Accumulation into b_h
            prof_end(PROF_MOE_SWIQ);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t kb_d = k_bits_slot(moe.exp_down.k_bits);
            if (use_moe_dedup) {
                HTwistMoeDownParams dp {
                    moe.exp_down.rows, moe.exp_down.num_blocks, moe.exp_down.block_stride,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block,
                    moe.exp_down.data_stride, moe.exp_down.scale_stride, eff_top_k
                };
                [enc setComputePipelineState:ctx->pso_moe_down_dedup[kb_d]];
                [enc setBuffer:moe.exp_down.data offset:0 atIndex:0];
                [enc setBuffer:moe.exp_down.w_scales offset:0 atIndex:1];
                [enc setBuffer:ctx->b_moe_xq8 offset:0 atIndex:2];
                [enc setBuffer:ctx->b_moe_xsc offset:0 atIndex:3];
                [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:4];
                [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:5];
                [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:6];
                [enc setBuffer:ctx->b_active_experts offset:0 atIndex:7];
                [enc setBuffer:ctx->b_moe_down offset:0 atIndex:8];
                [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                bind_f600_lut(enc, moe.exp_down.k_bits);
                [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 3u) / 4u, 1, dedup_max_exp)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MoeScatterReduceParams srp { ctx->d, eff_top_k };
                [enc setComputePipelineState:ctx->pso_moe_scatter_reduce];
                [enc setBuffer:ctx->b_moe_down offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:ctx->b_h offset:0 atIndex:2];
                [enc setBytes:&srp length:sizeof(srp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 255u) / 256u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (use_moe_matmat) {
                HTwistMoeMatmatParams dp {
                    moe.exp_down.rows, moe.exp_down.num_blocks, moe.exp_down.block_stride,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block,
                    moe.exp_down.data_stride, moe.exp_down.scale_stride, eff_top_k, 1u
                };
                id<MTLComputePipelineState> dn_pso = (moe_tile_bn == 16u)
                    ? ctx->pso_moe_matmat_64x16[kb_d]
                    : ((moe_tile_bn == 64u) ? ctx->pso_moe_matmat_32x64[kb_d] : ctx->pso_moe_matmat[kb_d]);
                [enc setComputePipelineState:dn_pso];
                [enc setBuffer:moe.exp_down.data offset:0 atIndex:0];
                [enc setBuffer:moe.exp_down.w_scales offset:0 atIndex:1];
                [enc setBuffer:ctx->b_moe_xq8 offset:0 atIndex:2];
                [enc setBuffer:ctx->b_moe_xsc offset:0 atIndex:3];
                [enc setBuffer:ctx->b_expert_offsets offset:0 atIndex:4];
                [enc setBuffer:ctx->b_expert_counts offset:0 atIndex:5];
                [enc setBuffer:ctx->b_bucket_pairs offset:0 atIndex:6];
                [enc setBuffer:ctx->b_tile_expert offset:0 atIndex:7];
                [enc setBuffer:ctx->b_tile_tbase offset:0 atIndex:8];
                [enc setBuffer:ctx->b_moe_down offset:0 atIndex:9];
                [enc setBytes:&dp length:sizeof(dp) atIndex:10];
                bind_f600_lut(enc, moe.exp_down.k_bits);
                [enc dispatchThreadgroupsWithIndirectBuffer:ctx->b_moe_indirect
                                       indirectBufferOffset:3u * sizeof(uint32_t)
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MoeScatterReduceParams srp { ctx->d, eff_top_k };
                [enc setComputePipelineState:ctx->pso_moe_scatter_reduce];
                [enc setBuffer:ctx->b_moe_down offset:0 atIndex:0];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:ctx->b_h offset:0 atIndex:2];
                [enc setBytes:&srp length:sizeof(srp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 255u) / 256u, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                HTwistMoeDownParams dp {
                    moe.exp_down.rows,
                    moe.exp_down.num_blocks,
                    moe.exp_down.block_stride,
                    moe.exp_down.num_groups,
                    moe.exp_down.groups_per_block,
                    moe.exp_down.data_stride,
                    moe.exp_down.scale_stride,
                    eff_top_k
                };
                // NR=4 wins on large hidden dims (d>=4096: 512+ TGs, 4x amortized routing & x-load); NR=2 wins on d<=2048
                const bool use_dn_nr4 = (ctx->d >= 4096u);
                [enc setComputePipelineState:(use_dn_nr4 ? ctx->pso_moe_down_nr4[kb_d] : ctx->pso_moe_down[kb_d])];
                [enc setBuffer:moe.exp_down.data offset:0 atIndex:0];
                [enc setBuffer:moe.exp_down.w_scales offset:0 atIndex:1];
                [enc setBuffer:ctx->b_moe_xq8 offset:0 atIndex:2];
                [enc setBuffer:ctx->b_moe_xsc offset:0 atIndex:3];
                [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:4];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:5];
                [enc setBuffer:ctx->b_h offset:0 atIndex:6];
                [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                bind_f600_lut(enc, moe.exp_down.k_bits);
                uint32_t dn_tgs_x = use_dn_nr4 ? ((ctx->d + 7u) / 8u) : ((ctx->d + 3u) / 4u);
                [enc dispatchThreadgroups:MTLSizeMake(dn_tgs_x, batch, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            prof_end(PROF_MOE_DN);

            // 6. Optional always-active Shared Expert (+ optional sigmoid gate)
            if (moe.has_shared_expert) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (!same_quant_bank_linear(moe.exp_gate, moe.shared_gate)) {
                    encode_quant_x(enc, ctx, moe.shared_gate, ctx->b_xnorm, batch);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                bool sh_up_shared = same_quant_input(moe.shared_gate, moe.shared_up);
                const bool can_fuse_sh_gu = (batch >= 9u && sh_up_shared
                    && moe.shared_gate.k_bits == moe.shared_up.k_bits
                    && moe.shared_gate.groups_per_block == moe.shared_up.groups_per_block
                    && moe.shared_gate.rows == moe.shared_up.rows
                    && moe.shared_gate.num_blocks == moe.shared_up.num_blocks);
                if (can_fuse_sh_gu) {
                    uint32_t kb_sh = k_bits_slot(moe.shared_gate.k_bits);
                    HTwistMatvecParams mp {
                        moe.shared_gate.rows,
                        moe.shared_gate.num_blocks,
                        moe.shared_gate.block_stride,
                        moe.shared_gate.num_groups,
                        moe.shared_gate.groups_per_block,
                        0u,
                        batch
                    };
                    [enc setComputePipelineState:ctx->pso_dense_gu_silu[kb_sh]];
                    [enc setBuffer:moe.shared_gate.data offset:0 atIndex:0];
                    [enc setBuffer:moe.shared_gate.w_scales offset:0 atIndex:1];
                    [enc setBuffer:moe.shared_up.data offset:0 atIndex:2];
                    [enc setBuffer:moe.shared_up.w_scales offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:4];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:5];
                    [enc setBuffer:ctx->b_gate offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    bind_f600_lut(enc, moe.shared_gate.k_bits);
                    [enc dispatchThreadgroups:MTLSizeMake((moe.shared_gate.rows + 31u) / 32u, (batch + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_quant_x(enc, ctx, moe.shared_down, ctx->b_gate, batch);
                } else {
                    encode_linear_only(enc, ctx, moe.shared_gate, ctx->b_gate, 0u, batch);
                    if (sh_up_shared) {
                        encode_linear_only(enc, ctx, moe.shared_up, ctx->b_up, 0u, batch);
                    } else {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        encode_quant_x(enc, ctx, moe.shared_up, ctx->b_xnorm, batch);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        encode_linear_only(enc, ctx, moe.shared_up, ctx->b_up, 0u, batch);
                    }

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    RhtQuantParams swp {
                        moe.shared_down.cols,
                        (moe.shared_down.groups_per_block == 8u) ? 32u : 128u,
                        moe.shared_down.num_groups,
                        moe.shared_down.has_rht,
                        ctx->act_qmax
                    };
                    [enc setComputePipelineState:ctx->pso_swiglu_rht_quant];
                    [enc setBuffer:ctx->b_gate offset:0 atIndex:0];
                    [enc setBuffer:ctx->b_up offset:0 atIndex:1];
                    [enc setBuffer:(moe.shared_down.has_rht ? moe.shared_down.rht_signs : ctx->dummy_buf) offset:0 atIndex:2];
                    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:3];
                    [enc setBuffer:ctx->b_xsc offset:0 atIndex:4];
                    [enc setBytes:&swp length:sizeof(swp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(moe.shared_down.cols / 128u, batch, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (!moe.has_shared_gate) {
                    encode_linear_only(enc, ctx, moe.shared_down, ctx->b_h, 1u, batch);
                } else {
                    encode_linear_only(enc, ctx, moe.shared_down, ctx->b_shared_out, 0u, batch);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    SigmoidGateAddParams sgp { ctx->d };
                    [enc setComputePipelineState:ctx->pso_sigmoid_gate_add];
                    [enc setBuffer:ctx->b_xnorm offset:0 atIndex:0];
                    [enc setBuffer:moe.shared_expert_gate offset:0 atIndex:1];
                    [enc setBuffer:ctx->b_shared_out offset:0 atIndex:2];
                    [enc setBuffer:ctx->b_h offset:0 atIndex:3];
                    [enc setBytes:&sgp length:sizeof(sgp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
    }

    // 2. Final RMSNorm + lm_head (+ optional GPU argmax)
    if (verify_all != 0u && compute_argmax != 0u) {
        // Batched lm_head + single-pass batched argmax for ALL `batch` tokens (arbitrary batch >= 1!)
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_rmsnorm_quant_x(
            enc, ctx, ctx->b_h, 0, ctx->final_norm, ctx->lm_head, 0u, batch
        );
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_linear_only(enc, ctx, ctx->lm_head, ctx->b_verify_logits, 0u, batch);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ctx->pso_argmax_batched];
        [enc setBuffer:ctx->b_verify_logits offset:0 atIndex:0];
        [enc setBuffer:(argmax_out_buf ? argmax_out_buf : ctx->b_gen_tokens) offset:argmax_out_offset atIndex:1];
        [enc setBytes:&ctx->vocab_size length:sizeof(ctx->vocab_size) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        prof_end(PROF_LMHEAD);
    } else if (compute_logits != 0u) {
        size_t last_h_offset = size_t(batch - 1u) * ctx->d * sizeof(float);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_rmsnorm_quant_x(
            enc, ctx, ctx->b_h, last_h_offset, ctx->final_norm, ctx->lm_head, 0u, 1u
        );
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_linear_only(enc, ctx, ctx->lm_head, ctx->b_logits, 0u, 1u);

        if (compute_argmax != 0u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_argmax(
                enc, ctx, ctx->b_logits, 0,
                argmax_out_buf ? argmax_out_buf : ctx->b_argmax, argmax_out_offset, 0u
            );
        }
        prof_end(PROF_LMHEAD);
    }
}

struct DetMatvecPow2ParamsHost {
    uint32_t rows, num_blocks, block_stride, num_groups, groups_per_block, add_residual;
    uint32_t expert_slot, data_stride, scale_stride, ilv;
};
struct DetRmsParamsHost { uint32_t dim; float eps; };
struct DetRhtQuantParamsHost { uint32_t cols, group_elems, num_groups, has_rht; float qmax; uint32_t signs_expert_slot; };
struct DetQkRopeKvParamsHost {
    uint32_t n_q_heads, n_kv_heads, head_dim, pos, has_q_norm, has_k_norm, q_norm_len, k_norm_len;
    float eps;
};
struct DetGqaParamsHost { uint32_t n_q_heads, n_kv_heads, head_dim, pos; float inv_sqrt_hd; };
struct DetMoeRouterParamsHost { uint32_t dim, num_experts, top_k, norm_topk_prob; };
struct DetAddScaledParamsHost { uint32_t n, slot, zero_first; };

static void encode_det_quant_and_linear(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> rht_signs,
    uint32_t cols, uint32_t num_groups, uint32_t groups_per_block, uint32_t has_rht,
    id<MTLBuffer> w_data, id<MTLBuffer> w_scales,
    uint32_t rows, uint32_t num_blocks, uint32_t block_stride, uint32_t k_bits,
    id<MTLBuffer> out_buf, uint32_t add_residual,
    uint32_t expert_slot, uint32_t data_stride, uint32_t scale_stride,
    uint32_t signs_expert_slot = 0xFFFFFFFFu,
    uint32_t ilv = 0u
) {
    uint32_t ge = (groups_per_block == 8u) ? 32u : 128u;
    DetRhtQuantParamsHost qp { cols, ge, num_groups, has_rht, ctx->act_qmax, signs_expert_slot };
    [enc setComputePipelineState:ctx->pso_det_rht64_quant_pow2];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:(rht_signs != nil ? rht_signs : ctx->dummy_buf) offset:0 atIndex:1];
    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
    [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
    [enc setBuffer:(ctx->b_topk_ids != nil ? ctx->b_topk_ids : ctx->dummy_buf) offset:0 atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(cols / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    DetMatvecPow2ParamsHost mp {
        rows, num_blocks, block_stride, num_groups, groups_per_block, add_residual,
        expert_slot, data_stride, scale_stride, ilv
    };
    [enc setComputePipelineState:ctx->pso_det_matvec_pow2[k_bits_slot(k_bits)]];
    [enc setBuffer:w_data offset:0 atIndex:0];
    [enc setBuffer:w_scales offset:0 atIndex:1];
    [enc setBuffer:ctx->b_xq8 offset:0 atIndex:2];
    [enc setBuffer:ctx->b_xsc offset:0 atIndex:3];
    [enc setBuffer:out_buf offset:0 atIndex:4];
    [enc setBuffer:(ctx->b_topk_ids != nil ? ctx->b_topk_ids : ctx->dummy_buf) offset:0 atIndex:5];
    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
    bind_f600_lut(enc, k_bits);
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void encode_single_token_det(
    id<MTLComputeCommandEncoder> enc,
    TwindragonMetalCtx* ctx,
    uint32_t token_id,
    uint32_t pos,
    uint32_t compute_logits
) {
    const bool full_det = (ctx->det_mode >= 2u);
    if (ctx->embed_bf16 != nil) {
        [enc setComputePipelineState:ctx->pso_embed_bf16];
        [enc setBuffer:ctx->embed_bf16 offset:0 atIndex:0];
        [enc setBuffer:ctx->b_h offset:0 atIndex:1];
        [enc setBytes:&ctx->d length:sizeof(ctx->d) atIndex:2];
        [enc setBytes:&token_id length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        EmbedHTwistParams ep {
            ctx->d, ctx->lm_head.num_blocks, ctx->lm_head.block_stride,
            ctx->lm_head.num_groups, ctx->lm_head.groups_per_block, ctx->lm_head.k_bits
        };
        [enc setComputePipelineState:ctx->pso_embed_htwist];
        [enc setBuffer:ctx->lm_head.data offset:0 atIndex:0];
        [enc setBuffer:ctx->lm_head.w_scales offset:0 atIndex:1];
        [enc setBuffer:ctx->b_h offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc setBytes:&token_id length:sizeof(uint32_t) atIndex:4];
        uint32_t chunks = ctx->d / 4u;
        uint32_t tgs_x = (chunks + 127u) / 128u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    auto do_rms = [&](id<MTLBuffer> x_in, id<MTLBuffer> w_norm, id<MTLBuffer> x_out) {
        if (full_det) {
            DetRmsParamsHost rp { ctx->d, ctx->eps };
            [enc setComputePipelineState:ctx->pso_det_rmsnorm];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:w_norm offset:0 atIndex:1];
            [enc setBuffer:x_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        } else {
            RmsNormParams rp { ctx->d, ctx->eps };
            [enc setComputePipelineState:ctx->pso_rmsnorm];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:w_norm offset:0 atIndex:1];
            [enc setBuffer:x_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    auto do_lin = [&](id<MTLBuffer> x_in, const MetalLinear& lin, id<MTLBuffer> y_out, uint32_t add_res) {
        encode_det_quant_and_linear(
            enc, ctx, x_in, lin.rht_signs, lin.cols, lin.num_groups, lin.groups_per_block, lin.has_rht,
            lin.data, lin.w_scales, lin.rows, lin.num_blocks, lin.block_stride, lin.k_bits,
            y_out, add_res, 0xFFFFFFFFu, 0u, 0u
        );
    };

    for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
        auto& ly = ctx->layers[l];
        do_rms(ctx->b_h, ly.input_norm, ctx->b_xnorm);
        do_lin(ctx->b_xnorm, ly.q_proj, ctx->b_q, 0u);
        do_lin(ctx->b_xnorm, ly.k_proj, ctx->b_k, 0u);
        do_lin(ctx->b_xnorm, ly.v_proj, ctx->b_v, 0u);

        if (ly.q_bias != nil) {
            uint32_t qd = ctx->n_q_heads * ctx->head_dim;
            [enc setComputePipelineState:ctx->pso_add_bias];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ly.q_bias offset:0 atIndex:1];
            [enc setBytes:&qd length:sizeof(qd) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((qd + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (ly.k_bias != nil) {
            uint32_t kvd = ctx->n_kv_heads * ctx->head_dim;
            [enc setComputePipelineState:ctx->pso_add_bias];
            [enc setBuffer:ctx->b_k offset:0 atIndex:0];
            [enc setBuffer:ly.k_bias offset:0 atIndex:1];
            [enc setBytes:&kvd length:sizeof(kvd) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kvd + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (ly.v_bias != nil) {
            uint32_t kvd = ctx->n_kv_heads * ctx->head_dim;
            [enc setComputePipelineState:ctx->pso_add_bias];
            [enc setBuffer:ctx->b_v offset:0 atIndex:0];
            [enc setBuffer:ly.v_bias offset:0 atIndex:1];
            [enc setBytes:&kvd length:sizeof(kvd) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kvd + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        float inv_sqrt_hd = 1.0f / std::sqrt(float(ctx->head_dim));
        if (full_det) {
            DetQkRopeKvParamsHost qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos,
                ly.has_q_norm ? 1u : 0u, ly.has_k_norm ? 1u : 0u,
                ly.q_norm_len, ly.k_norm_len, ctx->eps
            };
            [enc setComputePipelineState:ctx->pso_det_qk_norm_rope_kv];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:(ly.q_norm != nil ? ly.q_norm : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:(ly.k_norm != nil ? ly.k_norm : ctx->dummy_buf) offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:ly.k_cache offset:0 atIndex:7];
            [enc setBuffer:ly.v_cache offset:0 atIndex:8];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            DetGqaParamsHost gp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos, inv_sqrt_hd };
            [enc setComputePipelineState:ctx->pso_det_gqa_attn];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ly.k_cache offset:0 atIndex:1];
            [enc setBuffer:ly.v_cache offset:0 atIndex:2];
            [enc setBuffer:ctx->b_attn offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        } else {
            QkRopeKvParams qkp {
                ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos,
                ly.has_q_norm ? 1u : 0u, ly.has_k_norm ? 1u : 0u, ctx->eps, 0u
            };
            [enc setComputePipelineState:(ly.has_q_norm && ly.q_norm_len > ctx->head_dim) ? ctx->pso_qk_full_rope_kv : ctx->pso_qk_rope_kv];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ctx->b_k offset:0 atIndex:1];
            [enc setBuffer:ctx->b_v offset:0 atIndex:2];
            [enc setBuffer:(ly.q_norm != nil ? ly.q_norm : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:(ly.k_norm != nil ? ly.k_norm : ctx->dummy_buf) offset:0 atIndex:4];
            [enc setBuffer:ctx->rope_cos offset:0 atIndex:5];
            [enc setBuffer:ctx->rope_sin offset:0 atIndex:6];
            [enc setBuffer:ly.k_cache offset:0 atIndex:7];
            [enc setBuffer:ly.v_cache offset:0 atIndex:8];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads + ctx->n_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            GqaAttnParams gp { ctx->n_q_heads, ctx->n_kv_heads, ctx->head_dim, pos, inv_sqrt_hd, 0u };
            [enc setComputePipelineState:ctx->pso_gqa];
            [enc setBuffer:ctx->b_q offset:0 atIndex:0];
            [enc setBuffer:ly.k_cache offset:0 atIndex:1];
            [enc setBuffer:ly.v_cache offset:0 atIndex:2];
            [enc setBuffer:ctx->b_attn offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->n_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        do_lin(ctx->b_attn, ly.o_proj, ctx->b_h, 1u);
        do_rms(ctx->b_h, ly.post_attn_norm, ctx->b_xnorm);

        if (!ly.is_moe) {
            do_lin(ctx->b_xnorm, ly.gate_proj, ctx->b_gate, 0u);
            do_lin(ctx->b_xnorm, ly.up_proj, ctx->b_up, 0u);
            uint32_t inter_n = ctx->inter;
            [enc setComputePipelineState:ctx->pso_det_silu_mul];
            [enc setBuffer:ctx->b_gate offset:0 atIndex:0];
            [enc setBuffer:ctx->b_up offset:0 atIndex:1];
            [enc setBytes:&inter_n length:sizeof(inter_n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((inter_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            do_lin(ctx->b_gate, ly.down_proj, ctx->b_h, 1u);
        } else {
            auto& moe = ly.moe;
            DetMoeRouterParamsHost mrp { ctx->d, moe.num_experts, moe.top_k, moe.norm_topk_prob };
            [enc setComputePipelineState:ctx->pso_det_moe_router];
            [enc setBuffer:ctx->b_xnorm offset:0 atIndex:0];
            [enc setBuffer:moe.router_gate offset:0 atIndex:1];
            [enc setBuffer:ctx->b_topk_ids offset:0 atIndex:2];
            [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:3];
            [enc setBytes:&mrp length:sizeof(mrp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            uint32_t mi = moe.moe_inter;
            const bool gu_ilv = (moe.exp_gate.data == moe.exp_up.data);
            for (uint32_t k = 0u; k < moe.top_k; ++k) {
                encode_det_quant_and_linear(
                    enc, ctx, ctx->b_xnorm, moe.exp_gate.rht_signs, moe.exp_gate.cols,
                    moe.exp_gate.num_groups, moe.exp_gate.groups_per_block, moe.exp_gate.has_rht,
                    moe.exp_gate.data, moe.exp_gate.w_scales, moe.exp_gate.rows,
                    moe.exp_gate.num_blocks, moe.exp_gate.block_stride, moe.exp_gate.k_bits,
                    ctx->b_moe_gate, 0u, k, moe.exp_gate.data_stride, moe.exp_gate.scale_stride,
                    0xFFFFFFFFu, gu_ilv ? 1u : 0u
                );
                encode_det_quant_and_linear(
                    enc, ctx, ctx->b_xnorm, moe.exp_up.rht_signs, moe.exp_up.cols,
                    moe.exp_up.num_groups, moe.exp_up.groups_per_block, moe.exp_up.has_rht,
                    moe.exp_up.data, moe.exp_up.w_scales, moe.exp_up.rows,
                    moe.exp_up.num_blocks, moe.exp_up.block_stride, moe.exp_up.k_bits,
                    ctx->b_moe_up, 0u, k, moe.exp_up.data_stride, moe.exp_up.scale_stride,
                    0xFFFFFFFFu, gu_ilv ? 2u : 0u
                );
                [enc setComputePipelineState:ctx->pso_det_silu_mul];
                [enc setBuffer:ctx->b_moe_gate offset:0 atIndex:0];
                [enc setBuffer:ctx->b_moe_up offset:0 atIndex:1];
                [enc setBytes:&mi length:sizeof(mi) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((mi + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_det_quant_and_linear(
                    enc, ctx, ctx->b_moe_gate, moe.exp_down.rht_signs, moe.exp_down.cols,
                    moe.exp_down.num_groups, moe.exp_down.groups_per_block, moe.exp_down.has_rht,
                    moe.exp_down.data, moe.exp_down.w_scales, moe.exp_down.rows,
                    moe.exp_down.num_blocks, moe.exp_down.block_stride, moe.exp_down.k_bits,
                    ctx->b_moe_down, 0u, k, moe.exp_down.data_stride, moe.exp_down.scale_stride, k
                );
                DetAddScaledParamsHost asp { ctx->d, k, (k == 0u) ? 1u : 0u };
                [enc setComputePipelineState:ctx->pso_det_add_scaled];
                [enc setBuffer:ctx->b_attn offset:0 atIndex:0];
                [enc setBuffer:ctx->b_moe_down offset:0 atIndex:1];
                [enc setBuffer:ctx->b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&asp length:sizeof(asp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            DetAddScaledParamsHost fin_p { ctx->d, 0xFFFFFFFFu, 0u };
            [enc setComputePipelineState:ctx->pso_det_add_scaled];
            [enc setBuffer:ctx->b_h offset:0 atIndex:0];
            [enc setBuffer:ctx->b_attn offset:0 atIndex:1];
            [enc setBuffer:ctx->dummy_buf offset:0 atIndex:2];
            [enc setBytes:&fin_p length:sizeof(fin_p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ctx->d + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    do_rms(ctx->b_h, ctx->final_norm, ctx->b_xnorm);
    if (compute_logits != 0u) {
        do_lin(ctx->b_xnorm, ctx->lm_head, ctx->b_logits, 0u);
    }
}

void twindragon_metal_set_det_mode(void* ptr, uint32_t mode) {
    if (ptr) {
        static_cast<TwindragonMetalCtx*>(ptr)->det_mode = mode;
    }
}

void twindragon_metal_step(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    uint32_t compute_logits,
    float* out_logits,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        ensure_kv_capacity(ctx, pos + 1u);
        ensure_residency(ctx);
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (ctx->det_mode > 0u) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_single_token_det(enc, ctx, token_id, pos, compute_logits);
            [enc endEncoding];
        } else {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_batch_pass(enc, ctx, &token_id, nil, 0, 1u, pos, compute_logits, 0u, nil, 0);
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        if (compute_logits != 0u && out_logits != nullptr) {
            memcpy(out_logits, ctx->b_logits.contents, size_t(ctx->vocab_size) * sizeof(float));
        }
    }
}

uint32_t twindragon_metal_step_greedy(
    void* ptr,
    uint32_t token_id,
    uint32_t pos,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        ensure_kv_capacity(ctx, pos + 1u);
        ensure_residency(ctx);
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_batch_pass(enc, ctx, &token_id, nil, 0, 1u, pos, 1u, 1u, ctx->b_argmax, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        return *static_cast<const uint32_t*>(ctx->b_argmax.contents);
    }
}

// Pipelined GPU-chained multi-step greedy decode: encodes chunks of 4 steps back-to-back
// on GPU via b_gen_tokens (zero CPU round-trip per token, overlaps CPU encoding with GPU!).
void twindragon_metal_step_greedy_n(
    void* ptr,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t* out_tokens,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (n_steps == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return;
        }
        ensure_kv_capacity(ctx, start_pos + n_steps);
        ensure_residency(ctx);
        if (size_t(n_steps) + 1u > ctx->gen_tokens_cap) {
            size_t new_cap = ctx->gen_tokens_cap;
            while (new_cap < size_t(n_steps) + 1u) new_cap *= 2u;
            ctx->gen_tokens_cap = new_cap;
            ctx->b_gen_tokens = make_shared(ctx->device, nullptr, new_cap * sizeof(uint32_t));
        }
        uint32_t* gen = static_cast<uint32_t*>(ctx->b_gen_tokens.contents);
        gen[0] = first_token;

        const uint32_t CHUNK = 4u;
        std::vector<id<MTLCommandBuffer>> cbs;
        cbs.reserve((n_steps + CHUNK - 1u) / CHUNK);

        for (uint32_t s = 0u; s < n_steps; s += CHUNK) {
            uint32_t cnt = (s + CHUNK <= n_steps) ? CHUNK : (n_steps - s);
            if (ctx->profile_enabled && s + cnt == n_steps && cnt > 0u) {
                // Run first cnt-1 steps normally, then profile the final decode step!
                if (cnt > 1u) {
                    id<MTLCommandBuffer> cb0 = [ctx->queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (uint32_t k = 0u; k < cnt - 1u; ++k) {
                        uint32_t idx = s + k;
                        if (k > 0u) [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        encode_batch_pass(
                            enc0, ctx,
                            nullptr, ctx->b_gen_tokens, size_t(idx) * sizeof(uint32_t),
                            1u, start_pos + idx, 1u, 1u,
                            ctx->b_gen_tokens, size_t(idx + 1u) * sizeof(uint32_t)
                        );
                    }
                    [enc0 endEncoding];
                    [cb0 commit];
                    cbs.push_back(cb0);
                }
                uint32_t idx = s + cnt - 1u;
                MetalProf prof;
                id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_batch_pass(
                    enc, ctx,
                    nullptr, ctx->b_gen_tokens, size_t(idx) * sizeof(uint32_t),
                    1u, start_pos + idx, 1u, 1u,
                    ctx->b_gen_tokens, size_t(idx + 1u) * sizeof(uint32_t),
                    0u, &cb, &prof
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                prof.finish();
                prof.print("dec", 1u, start_pos + idx);
                cbs.push_back(cb);
                continue;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (uint32_t k = 0u; k < cnt; ++k) {
                uint32_t idx = s + k;
                if (k > 0u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                encode_batch_pass(
                    enc, ctx,
                    nullptr, ctx->b_gen_tokens, size_t(idx) * sizeof(uint32_t),
                    1u, start_pos + idx, 1u, 1u,
                    ctx->b_gen_tokens, size_t(idx + 1u) * sizeof(uint32_t)
                );
            }
            [enc endEncoding];
            [cb commit];
            cbs.push_back(cb);
        }

        [cbs.back() waitUntilCompleted];
        if (out_gpu_ms) {
            double total_ms = 0.0;
            for (id<MTLCommandBuffer> cb : cbs) {
                total_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            }
            *out_gpu_ms = total_ms;
        }
        if (out_tokens) {
            memcpy(out_tokens, gen + 1u, size_t(n_steps) * sizeof(uint32_t));
        }
    }
}

// Parallel speculative verification pass: runs `count` (1..16) tokens in ONE expert-deduplicated
// GPU command buffer, overwrites KV[start_pos .. start_pos + count - 1] with exact K/V, and writes
// greedy argmax next-token predictions for ALL `count` positions into `out_argmax[0..count-1]`.
void twindragon_metal_verify_greedy(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    uint32_t* out_argmax,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (count == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return;
        }
        if (count > 16u) count = 16u;
        ensure_kv_capacity(ctx, start_pos + count);
        ensure_residency(ctx);
        size_t need_logits = size_t(count) * size_t(ctx->vocab_size);
        if (need_logits > ctx->verify_logits_cap) {
            ctx->verify_logits_cap = need_logits;
            ctx->b_verify_logits = make_private(ctx->device, need_logits * sizeof(float));
        }
        if (size_t(count) > ctx->gen_tokens_cap) {
            ctx->gen_tokens_cap = count;
            ctx->b_gen_tokens = make_shared(ctx->device, nullptr, size_t(count) * sizeof(uint32_t));
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_batch_pass(
            enc, ctx, tokens, nil, 0, count, start_pos,
            1u, 1u, ctx->b_gen_tokens, 0, 1u
        );
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        if (out_argmax) {
            memcpy(out_argmax, ctx->b_gen_tokens.contents, size_t(count) * sizeof(uint32_t));
        }
    }
}

void twindragon_metal_prefill(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    float* out_logits,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (count == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return;
        }
        ensure_kv_capacity(ctx, start_pos + count);
        ensure_residency(ctx);
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
            uint32_t chunk = count - offset;
            if (chunk > ctx->batch_max) chunk = ctx->batch_max;
            uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
            if (offset > 0u) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_batch_pass(enc, ctx, tokens + offset, nil, 0, chunk, start_pos + offset, is_last, 0u, nil, 0);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        if (out_logits != nullptr) {
            memcpy(out_logits, ctx->b_logits.contents, size_t(ctx->vocab_size) * sizeof(float));
        }
    }
}

uint32_t twindragon_metal_prefill_greedy(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (count == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return 0u;
        }
        ensure_kv_capacity(ctx, start_pos + count);
        ensure_residency(ctx);
        MetalProf prof;
        MetalProf* prof_ptr = ctx->profile_enabled ? &prof : nullptr;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
            uint32_t chunk = count - offset;
            if (chunk > ctx->batch_max) chunk = ctx->batch_max;
            uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
            if (offset > 0u) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_batch_pass(
                enc, ctx, tokens + offset, nil, 0, chunk, start_pos + offset,
                is_last, is_last, ctx->b_argmax, 0, 0u,
                prof_ptr ? &cb : nullptr, prof_ptr
            );
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (prof_ptr) {
            prof.finish();
            prof.print("pp", count, start_pos);
        }

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        return *static_cast<const uint32_t*>(ctx->b_argmax.contents);
    }
}

uint32_t twindragon_metal_prefill_slot_greedy(
    void* ptr,
    uint32_t slot,
    uint32_t slot_stride,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t start_pos,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (count == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return 0u;
        }
        uint32_t kv_off = slot * slot_stride;
        uint32_t kv_needed = kv_off + start_pos + count;
        if (kv_needed < (slot + 1u) * slot_stride) kv_needed = (slot + 1u) * slot_stride;
        ensure_kv_capacity_raw(ctx, kv_needed);
        ensure_residency(ctx);
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
            uint32_t chunk = count - offset;
            if (chunk > ctx->batch_max) chunk = ctx->batch_max;
            uint32_t is_last = (offset + chunk == count) ? 1u : 0u;
            if (offset > 0u) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_batch_pass(
                enc, ctx, tokens + offset, nil, 0, chunk, start_pos + offset,
                is_last, is_last, ctx->b_argmax, 0, 0u, nullptr, nullptr, kv_off
            );
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        return *static_cast<const uint32_t*>(ctx->b_argmax.contents);
    }
}

void twindragon_metal_step_batch_greedy(
    void* ptr,
    uint32_t batch,
    uint32_t slot_stride,
    const uint32_t* slots,
    const uint32_t* tokens,
    const uint32_t* positions,
    uint32_t* out_next_tokens,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (batch == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return;
        }
        const uint32_t sp = ctx->shared_prefix_len;
        uint32_t max_pos = 0u;
        uint32_t max_kv_needed = 0u;
        for (uint32_t i = 0u; i < batch; ++i) {
            if (positions[i] > max_pos) max_pos = positions[i];
            uint32_t need = (sp > 0u && positions[i] >= sp)
                ? (sp + slots[i] * slot_stride + (positions[i] - sp) + 1u)
                : (slots[i] * slot_stride + positions[i] + 1u);
            if (need > max_kv_needed) max_kv_needed = need;
        }
        ensure_kv_capacity_raw(ctx, max_kv_needed);
        ensure_batch_decode_scratch(ctx, batch, sp > 0u);
        ensure_residency(ctx);

        uint32_t* args = static_cast<uint32_t*>(ctx->b_batch_args.contents);
        memcpy(args,              tokens,    size_t(batch) * sizeof(uint32_t));
        memcpy(args + batch,      positions, size_t(batch) * sizeof(uint32_t));
        memcpy(args + 2u * batch, slots,     size_t(batch) * sizeof(uint32_t));

        MetalProf prof;
        MetalProf* prof_ptr = ctx->profile_enabled ? &prof : nullptr;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_batch_pass(
            enc, ctx, nullptr,
            ctx->b_batch_args, 0,
            batch, max_pos,
            1u, 1u,
            ctx->b_batch_argmax, 0,
            1u, // verify_all=1 -> batched lm_head + argmax across all `batch` tokens!
            prof_ptr ? &cb : nullptr, prof_ptr,
            0u,
            ctx->b_batch_args, size_t(batch) * sizeof(uint32_t),
            ctx->b_batch_args, size_t(batch) * 2u * sizeof(uint32_t),
            slot_stride
        );
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (prof_ptr) {
            prof.finish();
            prof.print(sp > 0u ? "cas" : "bat", batch, max_pos);
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        if (out_next_tokens) {
            memcpy(out_next_tokens, ctx->b_batch_argmax.contents, size_t(batch) * sizeof(uint32_t));
        }
    }
}

struct EvalProbeParams {
    uint32_t vocab_size;
    uint32_t topk;
    uint32_t out_base;
};

void twindragon_metal_eval_probe_chunk(
    void* ptr,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t score_start,
    const uint32_t* targets,
    uint32_t n_scored,
    uint32_t topk,
    const uint32_t* ref_topk_ids,
    uint32_t* out_argmax,
    double* out_lse,
    float* out_tgt,
    float* out_topk,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (count == 0u || n_scored == 0u) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return;
        }
        ensure_kv_capacity(ctx, count);
        const uint32_t LM_SLICE = 64u;
        ensure_batch_decode_scratch(ctx, (n_scored < LM_SLICE) ? n_scored : LM_SLICE, false);
        ensure_residency(ctx);

        id<MTLBuffer> b_targets = make_shared(ctx->device, targets, size_t(n_scored) * sizeof(uint32_t));
        id<MTLBuffer> b_ref_tk  = (topk > 0u && ref_topk_ids != nullptr)
            ? make_shared(ctx->device, ref_topk_ids, size_t(n_scored) * size_t(topk) * sizeof(uint32_t))
            : ctx->dummy_buf;
        id<MTLBuffer> b_out_am  = make_shared(ctx->device, nullptr, size_t(n_scored) * sizeof(uint32_t));
        id<MTLBuffer> b_out_lse = make_shared(ctx->device, nullptr, size_t(n_scored) * sizeof(float));
        id<MTLBuffer> b_out_tgt = make_shared(ctx->device, nullptr, size_t(n_scored) * sizeof(float));
        id<MTLBuffer> b_out_tk  = (topk > 0u)
            ? make_shared(ctx->device, nullptr, size_t(n_scored) * size_t(topk) * sizeof(float))
            : ctx->dummy_buf;

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        for (uint32_t offset = 0u; offset < count; offset += ctx->batch_max) {
            uint32_t chunk = count - offset;
            if (chunk > ctx->batch_max) chunk = ctx->batch_max;
            if (offset > 0u) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_batch_pass(
                enc, ctx, tokens + offset, nil, 0, chunk, offset,
                0u, 0u, nil, 0
            );

            uint32_t s_lo = (score_start > offset) ? score_start : offset;
            uint32_t s_hi = offset + chunk;
            if (s_hi > score_start + n_scored) s_hi = score_start + n_scored;
            if (s_lo < s_hi) {
                for (uint32_t pos = s_lo; pos < s_hi; pos += LM_SLICE) {
                    uint32_t sn = s_hi - pos;
                    if (sn > LM_SLICE) sn = LM_SLICE;
                    uint32_t local_idx = pos - offset;
                    uint32_t out_base = pos - score_start;
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_rmsnorm_quant_x(
                        enc, ctx, ctx->b_h, size_t(local_idx) * ctx->d * sizeof(float),
                        ctx->final_norm, ctx->lm_head, 0u, sn
                    );
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_linear_only(enc, ctx, ctx->lm_head, ctx->b_verify_logits, 0u, sn);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    EvalProbeParams ep { ctx->vocab_size, topk, out_base };
                    [enc setComputePipelineState:ctx->pso_eval_probe_stats];
                    [enc setBuffer:ctx->b_verify_logits offset:0 atIndex:0];
                    [enc setBuffer:b_targets offset:0 atIndex:1];
                    [enc setBuffer:b_ref_tk offset:0 atIndex:2];
                    [enc setBuffer:b_out_am offset:0 atIndex:3];
                    [enc setBuffer:b_out_lse offset:0 atIndex:4];
                    [enc setBuffer:b_out_tgt offset:0 atIndex:5];
                    [enc setBuffer:b_out_tk offset:0 atIndex:6];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, sn, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
        if (out_argmax) memcpy(out_argmax, b_out_am.contents, size_t(n_scored) * sizeof(uint32_t));
        if (out_lse) {
            const float* lf = static_cast<const float*>(b_out_lse.contents);
            for (uint32_t i = 0u; i < n_scored; ++i) out_lse[i] = double(lf[i]);
        }
        if (out_tgt) memcpy(out_tgt, b_out_tgt.contents, size_t(n_scored) * sizeof(float));
        if (topk > 0u && out_topk) {
            memcpy(out_topk, b_out_tk.contents, size_t(n_scored) * size_t(topk) * sizeof(float));
        }
    }
}

void twindragon_metal_destroy(void* ptr) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (@available(macOS 15.0, *)) {
            if (ctx->residency_set != nil) {
                [ctx->queue removeResidencySet:(id<MTLResidencySet>)ctx->residency_set];
                ctx->residency_set = nil;
            }
        }
        delete ctx;
    }
}

uint32_t twindragon_metal_export_kv_f16(
    void* ptr,
    uint32_t layer,
    uint32_t start_pos,
    uint32_t count,
    uint16_t* out_k_f16,
    uint16_t* out_v_f16
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (!ctx || ctx->kv_mode != 0u || layer >= ctx->n_layers) return 1u;
        if (count == 0u) return 0u;
        if (start_pos + count > ctx->kv_cap) return 2u;
        const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
        const size_t byte_off = size_t(start_pos) * kv_dim * sizeof(uint16_t);
        const size_t bytes = size_t(count) * kv_dim * sizeof(uint16_t);
        id<MTLBuffer> stag_k = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> stag_v = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:ctx->layers[layer].k_cache sourceOffset:byte_off toBuffer:stag_k destinationOffset:0 size:bytes];
        [blit copyFromBuffer:ctx->layers[layer].v_cache sourceOffset:byte_off toBuffer:stag_v destinationOffset:0 size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out_k_f16, stag_k.contents, bytes);
        memcpy(out_v_f16, stag_v.contents, bytes);
        return 0u;
    }
}

void twindragon_metal_step_hidden(
    void* ptr,
    uint32_t pos,
    uint32_t kv_offset,
    float* in_out_hidden,
    double* out_gpu_ms
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        ensure_kv_capacity_raw(ctx, kv_offset + pos + 1u, false);
        ensure_residency(ctx);
        const size_t bytes = size_t(ctx->d) * sizeof(float);
        id<MTLBuffer> stag = [ctx->device newBufferWithBytes:in_out_hidden length:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:stag sourceOffset:0 toBuffer:ctx->b_h destinationOffset:0 size:bytes];
            [blit endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_batch_pass(
                enc, ctx, nullptr, nil, 0, 1u, pos, 0u, 0u, nil, 0,
                0u, nullptr, nullptr, kv_offset
            );
            [enc endEncoding];
        }
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:ctx->b_h sourceOffset:0 toBuffer:stag destinationOffset:0 size:bytes];
            [blit endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(in_out_hidden, stag.contents, bytes);
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
    }
}

uint32_t twindragon_metal_import_kv_f16(
    void* ptr,
    uint32_t layer,
    uint32_t start_pos,
    uint32_t count,
    const uint16_t* in_k_f16,
    const uint16_t* in_v_f16
) {
    @autoreleasepool {
        auto* ctx = static_cast<TwindragonMetalCtx*>(ptr);
        if (!ctx || ctx->kv_mode != 0u || layer >= ctx->n_layers) return 1u;
        if (count == 0u) return 0u;
        ensure_kv_capacity(ctx, start_pos + count);
        if (start_pos + count > ctx->kv_cap) return 2u;
        const size_t kv_dim = size_t(ctx->n_kv_heads) * size_t(ctx->head_dim);
        const size_t byte_off = size_t(start_pos) * kv_dim * sizeof(uint16_t);
        const size_t bytes = size_t(count) * kv_dim * sizeof(uint16_t);
        id<MTLBuffer> stag_k = [ctx->device newBufferWithBytes:in_k_f16 length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> stag_v = [ctx->device newBufferWithBytes:in_v_f16 length:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stag_k sourceOffset:0 toBuffer:ctx->layers[layer].k_cache destinationOffset:byte_off size:bytes];
        [blit copyFromBuffer:stag_v sourceOffset:0 toBuffer:ctx->layers[layer].v_cache destinationOffset:byte_off size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return 0u;
    }
}

} // extern "C"

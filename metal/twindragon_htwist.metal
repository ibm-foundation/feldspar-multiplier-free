// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 H-Twist Metal Shading Language (MSL) Kernels for Apple Silicon
//
// Zero-copy unified memory design:
// - Reads the EXACT same `HTwistBlockedMatrix` (`nibs`, `twists`) and
//   `HTwistGroupedMatrix` (`group_scales`) buffers produced by Rust `twindragon-kernels`!
// - Every 32-row block in `HTwistBlockedMatrix` maps 1-to-1 onto a 32-thread Apple GPU
//   simdgroup: thread `lane = row & 31` reads `nibs[... + lane]` with 100% coalesced
//   32-byte transactions, and all 32 threads broadcast ONE uniform `twists[b * chunks + c]`.
// - Threadgroup memory: `64 * 17 * 4 = 4.35 KiB` (`s_t16[64][17]`, odd stride avoids bank
//   conflicts), leaving >27 KiB free for high threadgroup occupancy.
// - ZERO integer multiply instructions in the select-add inner loop (100% bit-exact `int64_t`
//   matches Rust `matvec_htwist_ref`, AVX2, and Arm NEON!).
//
// Compile on macOS:
//   xcrun -sdk macosx metal -O2 -c metal/twindragon_htwist.metal -o build/twindragon_htwist.air
//   xcrun -sdk macosx metallib build/twindragon_htwist.air -o build/twindragon_htwist.metallib
// =============================================================================

#include <metal_stdlib>
using namespace metal;

constant uint TWINDRAGON_TG_TILE_CHUNKS = 64;

struct HTwistParams {
    uint rows;
    uint chunks;
};

struct HTwistGroupedParams {
    uint rows;
    uint chunks;
    uint group_chunks;
    uint num_groups;
};

// Build the single 16-entry H-Twist table T16 for one 4-element chunk (a, b, c, d):
//   t[0..8]  = twist 0 (all 8 odd-half sign patterns)
//   t[8..16] = twist 1 (beta-twisted D4* dual, 2x even pairs)
// Cost: 16 additions + 8 shifts, ZERO multiplications.
inline void build_htwist_table16_tg(
    int32_t a, int32_t b, int32_t c, int32_t d,
    threadgroup int32_t* t
) {
    int32_t ab_p = a + b;
    int32_t ab_m = a - b;
    int32_t cd_p = c + d;
    int32_t cd_m = c - d;
    t[0]  = ab_p + cd_p;
    t[1]  = ab_p + cd_m;
    t[2]  = ab_p - cd_m;
    t[3]  = ab_p - cd_p;
    t[4]  = ab_m + cd_p;
    t[5]  = ab_m + cd_m;
    t[6]  = ab_m - cd_m;
    t[7]  = ab_m - cd_p;
    t[8]  = -((b + d) << 1);
    t[9]  = -((b + c) << 1);
    t[10] =   (c - b) << 1;
    t[11] =   (d - b) << 1;
    t[12] = -((a + d) << 1);
    t[13] = -((a + c) << 1);
    t[14] =   (c - a) << 1;
    t[15] =   (d - a) << 1;
}

inline int64_t eval_nib_term_i64(const threadgroup int32_t* t16, uint tw_off, uint nib) {
    int32_t raw  = t16[tw_off | (nib & 7u)];
    int32_t mask = -int32_t((nib >> 3) & 1u);
    return int64_t((raw ^ mask) - mask);
}

inline int32_t eval_nib_term_i32(const threadgroup int32_t* t16, uint tw_off, uint nib) {
    int32_t raw  = t16[tw_off | (nib & 7u)];
    int32_t mask = -int32_t((nib >> 3) & 1u);
    return (raw ^ mask) - mask;
}

// -----------------------------------------------------------------------------
// 1. Bit-Exact `H2-Twist` Metal Kernel (K = 2, 2.25 bpw, 1.125 B/chunk)
//    Dispatch: threadsPerThreadgroup = (256, 1, 1) (multiple of 32),
//              threadsPerGrid = (padded_rows, 1, 1).
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_k2_metal(
    device const uint8_t*  nibs   [[buffer(0)]],
    device const uint32_t* twists [[buffer(1)]],
    device const int4*     x4     [[buffer(2)]],
    device int64_t*        out    [[buffer(3)]],
    constant HTwistParams& params [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup int32_t s_t16[TWINDRAGON_TG_TILE_CHUNKS][17];

    const uint rows   = params.rows;
    const uint chunks = params.chunks;
    const uint row    = gid;
    const uint blk    = row >> 5;
    const uint lane   = row & 31u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * chunks * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    for (uint c0 = 0; c0 < chunks; c0 += TWINDRAGON_TG_TILE_CHUNKS) {
        const uint tile_len = min(TWINDRAGON_TG_TILE_CHUNKS, chunks - c0);
        for (uint k = tid; k < tile_len; k += bdim) {
            int4 xc = x4[c0 + k];
            build_htwist_table16_tg(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            for (uint k = 0; k < tile_len; ++k) {
                uint c      = c0 + k;
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                uint n01    = nib_blk[c * 32u + lane];
                int64_t s   = eval_nib_term_i64(s_t16[k], tw_off, n01 & 0xFu)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n01 >> 4) << 1);
                acc += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 2. Bit-Exact `H3-Twist` Metal Kernel (K = 3, 3.25 bpw, 1.625 B/chunk)
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_k3_metal(
    device const uint8_t*  nibs   [[buffer(0)]],
    device const uint32_t* twists [[buffer(1)]],
    device const int4*     x4     [[buffer(2)]],
    device int64_t*        out    [[buffer(3)]],
    constant HTwistParams& params [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup int32_t s_t16[TWINDRAGON_TG_TILE_CHUNKS][17];

    const uint rows   = params.rows;
    const uint chunks = params.chunks;
    const uint row    = gid;
    const uint blk    = row >> 5;
    const uint lane   = row & 31u;
    const uint planes = ((chunks + 1u) >> 1) * 3u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * planes * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    for (uint c0 = 0; c0 < chunks; c0 += TWINDRAGON_TG_TILE_CHUNKS) {
        const uint tile_len = min(TWINDRAGON_TG_TILE_CHUNKS, chunks - c0);
        for (uint k = tid; k < tile_len; k += bdim) {
            int4 xc = x4[c0 + k];
            build_htwist_table16_tg(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            for (uint k = 0; k < tile_len; ++k) {
                uint c      = c0 + k;
                uint pair   = c >> 1;
                uint is_odd = c & 1u;
                uint p_off  = pair * 3u * 32u;
                uint n01    = nib_blk[p_off + is_odd * 32u + lane];
                uint n2p    = nib_blk[p_off + 2u * 32u + lane];
                uint n2     = is_odd ? (n2p >> 4) : (n2p & 0xFu);
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                int64_t s   = eval_nib_term_i64(s_t16[k], tw_off, n01 & 0xFu)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n01 >> 4) << 1)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n2) << 2);
                acc += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 3. Bit-Exact `H4-Twist` Metal Kernel (K = 4, 4.25 bpw, 2.125 B/chunk)
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_k4_metal(
    device const uint8_t*  nibs   [[buffer(0)]],
    device const uint32_t* twists [[buffer(1)]],
    device const int4*     x4     [[buffer(2)]],
    device int64_t*        out    [[buffer(3)]],
    constant HTwistParams& params [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup int32_t s_t16[TWINDRAGON_TG_TILE_CHUNKS][17];

    const uint rows   = params.rows;
    const uint chunks = params.chunks;
    const uint row    = gid;
    const uint blk    = row >> 5;
    const uint lane   = row & 31u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * (chunks * 2u) * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    for (uint c0 = 0; c0 < chunks; c0 += TWINDRAGON_TG_TILE_CHUNKS) {
        const uint tile_len = min(TWINDRAGON_TG_TILE_CHUNKS, chunks - c0);
        for (uint k = tid; k < tile_len; k += bdim) {
            int4 xc = x4[c0 + k];
            build_htwist_table16_tg(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            for (uint k = 0; k < tile_len; ++k) {
                uint c      = c0 + k;
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                uint n01    = nib_blk[(2u * c) * 32u + lane];
                uint n23    = nib_blk[(2u * c + 1u) * 32u + lane];
                int64_t s   = eval_nib_term_i64(s_t16[k], tw_off, n01 & 0xFu)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n01 >> 4) << 1)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n23 & 0xFu) << 2)
                            + (eval_nib_term_i64(s_t16[k], tw_off, n23 >> 4) << 3);
                acc += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 4. Fused LLM Decode Kernel: `H4-Twist` with Per-Group Scale Flush (`float` output)
//    Directly consumes `HTwistGroupedMatrix` (`nibs`, `twists`, `group_scales`)!
//    Requires `group_chunks <= 64` (e.g. `group_chunks = 32` for 128-weight groups).
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_k4_grouped_metal(
    device const uint8_t*  nibs         [[buffer(0)]],
    device const uint32_t* twists       [[buffer(1)]],
    device const float*    group_scales [[buffer(2)]],
    device const int4*     x4_int       [[buffer(3)]],
    device const float*    x_scales     [[buffer(4)]],
    device float*          out          [[buffer(5)]],
    constant HTwistGroupedParams& p     [[buffer(6)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup int32_t s_t16[TWINDRAGON_TG_TILE_CHUNKS][17];

    const uint rows         = p.rows;
    const uint chunks       = p.chunks;
    const uint group_chunks = p.group_chunks;
    const uint num_groups   = p.num_groups;
    const uint row          = gid;
    const uint blk          = row >> 5;
    const uint lane         = row & 31u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * (chunks * 2u) * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    float f_acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        const uint c0 = g * group_chunks;
        for (uint k = tid; k < group_chunks; k += bdim) {
            int4 xc = x4_int[c0 + k];
            build_htwist_table16_tg(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            int32_t g_acc = 0;
            for (uint k = 0; k < group_chunks; ++k) {
                uint c      = c0 + k;
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                uint n01    = nib_blk[(2u * c) * 32u + lane];
                uint n23    = nib_blk[(2u * c + 1u) * 32u + lane];
                g_acc += eval_nib_term_i32(s_t16[k], tw_off, n01 & 0xFu)
                       + (eval_nib_term_i32(s_t16[k], tw_off, n01 >> 4) << 1)
                       + (eval_nib_term_i32(s_t16[k], tw_off, n23 & 0xFu) << 2)
                       + (eval_nib_term_i32(s_t16[k], tw_off, n23 >> 4) << 3);
            }
            float w_scale = group_scales[(size_t(blk) * num_groups + g) * 32u + lane];
            f_acc = fma(float(g_acc), w_scale * x_scales[g], f_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = f_acc;
    }
}


// -----------------------------------------------------------------------------
// 5. Ultra-Low-SRAM 1-Byte-Plane (`char`, 1.09 KiB) `H-Twist` Kernels (`|x| <= 31`, A6 1p)
//    Shrinks threadgroup memory 4x (`64 * 17 = 1,088 B`!) for maximum GPU occupancy and
//    accumulates each 64-chunk tile in 32-bit `int32_t` before flushing once to `int64_t`.
// -----------------------------------------------------------------------------
inline void build_htwist_table16_tg_i8(
    int32_t a, int32_t b, int32_t c, int32_t d,
    threadgroup char* t
) {
    int32_t ab_p = a + b;
    int32_t ab_m = a - b;
    int32_t cd_p = c + d;
    int32_t cd_m = c - d;
    t[0]  = char(ab_p + cd_p);
    t[1]  = char(ab_p + cd_m);
    t[2]  = char(ab_p - cd_m);
    t[3]  = char(ab_p - cd_p);
    t[4]  = char(ab_m + cd_p);
    t[5]  = char(ab_m + cd_m);
    t[6]  = char(ab_m - cd_m);
    t[7]  = char(ab_m - cd_p);
    t[8]  = char(-((b + d) << 1));
    t[9]  = char(-((b + c) << 1));
    t[10] = char(  (c - b) << 1);
    t[11] = char(  (d - b) << 1);
    t[12] = char(-((a + d) << 1));
    t[13] = char(-((a + c) << 1));
    t[14] = char(  (c - a) << 1);
    t[15] = char(  (d - a) << 1);
}

inline int32_t eval_nib_term_i8(const threadgroup char* t16, uint tw_off, uint nib) {
    int32_t raw  = int32_t(t16[tw_off | (nib & 7u)]);
    int32_t mask = -int32_t((nib >> 3) & 1u);
    return (raw ^ mask) - mask;
}

kernel void twindragon_htwist_k2_1p_metal(
    device const uint8_t*  nibs   [[buffer(0)]],
    device const uint32_t* twists [[buffer(1)]],
    device const int4*     x4     [[buffer(2)]],
    device int64_t*        out    [[buffer(3)]],
    constant HTwistParams& params [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup char s_t16[TWINDRAGON_TG_TILE_CHUNKS][17]; // Only 1,088 bytes!

    const uint rows   = params.rows;
    const uint chunks = params.chunks;
    const uint row    = gid;
    const uint blk    = row >> 5;
    const uint lane   = row & 31u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * chunks * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    for (uint c0 = 0; c0 < chunks; c0 += TWINDRAGON_TG_TILE_CHUNKS) {
        const uint tile_len = min(TWINDRAGON_TG_TILE_CHUNKS, chunks - c0);
        for (uint k = tid; k < tile_len; k += bdim) {
            int4 xc = x4[c0 + k];
            build_htwist_table16_tg_i8(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            int32_t tile_acc = 0;
            for (uint k = 0; k < tile_len; ++k) {
                uint c      = c0 + k;
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                uint n01    = nib_blk[c * 32u + lane];
                tile_acc += eval_nib_term_i8(s_t16[k], tw_off, n01 & 0xFu)
                          + (eval_nib_term_i8(s_t16[k], tw_off, n01 >> 4) << 1);
            }
            acc += int64_t(tile_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = acc;
    }
}

kernel void twindragon_htwist_k4_1p_metal(
    device const uint8_t*  nibs   [[buffer(0)]],
    device const uint32_t* twists [[buffer(1)]],
    device const int4*     x4     [[buffer(2)]],
    device int64_t*        out    [[buffer(3)]],
    constant HTwistParams& params [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]]
) {
    threadgroup char s_t16[TWINDRAGON_TG_TILE_CHUNKS][17]; // Only 1,088 bytes!

    const uint rows   = params.rows;
    const uint chunks = params.chunks;
    const uint row    = gid;
    const uint blk    = row >> 5;
    const uint lane   = row & 31u;

    device const uint8_t*  nib_blk = nibs   + size_t(blk) * (chunks * 2u) * 32u;
    device const uint32_t* tw_blk  = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    for (uint c0 = 0; c0 < chunks; c0 += TWINDRAGON_TG_TILE_CHUNKS) {
        const uint tile_len = min(TWINDRAGON_TG_TILE_CHUNKS, chunks - c0);
        for (uint k = tid; k < tile_len; k += bdim) {
            int4 xc = x4[c0 + k];
            build_htwist_table16_tg_i8(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < rows) {
            int32_t tile_acc = 0;
            for (uint k = 0; k < tile_len; ++k) {
                uint c      = c0 + k;
                uint tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                uint n01    = nib_blk[(2u * c) * 32u + lane];
                uint n23    = nib_blk[(2u * c + 1u) * 32u + lane];
                tile_acc += eval_nib_term_i8(s_t16[k], tw_off, n01 & 0xFu)
                          + (eval_nib_term_i8(s_t16[k], tw_off, n01 >> 4) << 1)
                          + (eval_nib_term_i8(s_t16[k], tw_off, n23 & 0xFu) << 2)
                          + (eval_nib_term_i8(s_t16[k], tw_off, n23 >> 4) << 3);
            }
            acc += int64_t(tile_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// =============================================================================
// 6. High-Throughput Simdgroup-Cooperative Integer-Dot `H-Twist` Metal Kernels
//    Zero-copy compatible with Rust `HTwistDotMatrix` (`72 / 104 / 136 B` per 256 weights)!
//    - ZERO threadgroup SRAM, ZERO threadgroup barriers -> maximum Apple GPU occupancy!
//    - 32-thread simdgroup cooperates on 1 row with coalesced 16-byte loads!
//    - Exact `int64_t` reduction via `simd_shuffle_down` (bit-exact with Rust `matvec_htwist_ref`!).
// =============================================================================

struct HTwistDotParams {
    uint rows;
    uint num_blocks;     // ceil(chunks / 64), each block = 256 weights
    uint block_stride;   // 72 (K=2), 104 (K=3), 136 (K=4)
};

struct HTwistDotGroupedParams {
    uint rows;
    uint num_blocks;
    uint block_stride;
    uint num_groups;     // 2 * num_blocks for G128 (128 weights per group)
};

inline int64_t simd_sum_i64(int64_t v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        uint2 parts = as_type<uint2>(v);
        uint2 other = uint2(
            simd_shuffle_down(parts.x, offset),
            simd_shuffle_down(parts.y, offset)
        );
        v += as_type<int64_t>(other);
    }
    return v;
}

inline int32_t dot4_twisted_i8(int32_t u0, int32_t u1, int32_t u2, int32_t u3,
                               int32_t max_odd, uint tw, char4 xv) {
    int32_t q0 = (u0 << 1) - max_odd;
    int32_t q1 = (u1 << 1) - max_odd;
    int32_t q2 = (u2 << 1) - max_odd;
    int32_t q3 = (u3 << 1) - max_odd;
    int4 x0 = int4(xv);
    int4 x1 = int4(-(x0.x + x0.y), x0.x - x0.y, -(x0.z + x0.w), x0.z - x0.w);
    int4 v  = select(x0, x1, tw != 0u);
    return q0 * v.x + q1 * v.y + q2 * v.z + q3 * v.w;
}

// -----------------------------------------------------------------------------
// 6a. `H4-Twist` Simdgroup-Cooperative Dot Kernel (`K = 4`, 4.25 bpw, 136 B / 256 weights)
//     Dispatch: threadsPerThreadgroup = (128, 1, 1) (4 simdgroups = 4 rows/TG),
//               threadsPerGrid = (ceil(rows/4) * 128, 1, 1).
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_dot_k4_metal(
    device const uint8_t*      data   [[buffer(0)]],
    device const char4*        x4     [[buffer(1)]], // [num_blocks * 64] A8 activations (`|x| <= 127`)
    device int64_t*            out    [[buffer(2)]],
    constant HTwistDotParams&  p      [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;

    const uint nb = p.num_blocks;
    const uint stride = p.block_stride;
    device const uint8_t* row_ptr = data + size_t(row) * nb * stride;

    const uint sb_off = lane >> 3;
    const uint g      = lane & 7u;

    int64_t acc = 0;
    for (uint b = sb_off; b < nb; b += 4u) {
        device const uint8_t* blk = row_ptr + size_t(b) * stride;
        uchar4 raw0 = *(device const uchar4*)(blk + g * 16u + 0u);
        uchar4 raw1 = *(device const uchar4*)(blk + g * 16u + 4u);
        uchar4 raw2 = *(device const uchar4*)(blk + g * 16u + 8u);
        uchar4 raw3 = *(device const uchar4*)(blk + g * 16u + 12u);
        uint tw8 = uint(blk[128u + g]);

        uint xc_base = b * 64u + g * 8u;
        int32_t s = 0;
        s += dot4_twisted_i8(raw0.x & 15, raw0.y & 15, raw0.z & 15, raw0.w & 15, 15, (tw8 >> 0) & 1u, x4[xc_base + 0u]);
        s += dot4_twisted_i8(raw1.x & 15, raw1.y & 15, raw1.z & 15, raw1.w & 15, 15, (tw8 >> 1) & 1u, x4[xc_base + 1u]);
        s += dot4_twisted_i8(raw2.x & 15, raw2.y & 15, raw2.z & 15, raw2.w & 15, 15, (tw8 >> 2) & 1u, x4[xc_base + 2u]);
        s += dot4_twisted_i8(raw3.x & 15, raw3.y & 15, raw3.z & 15, raw3.w & 15, 15, (tw8 >> 3) & 1u, x4[xc_base + 3u]);
        s += dot4_twisted_i8(raw0.x >> 4, raw0.y >> 4, raw0.z >> 4, raw0.w >> 4, 15, (tw8 >> 4) & 1u, x4[xc_base + 4u]);
        s += dot4_twisted_i8(raw1.x >> 4, raw1.y >> 4, raw1.z >> 4, raw1.w >> 4, 15, (tw8 >> 5) & 1u, x4[xc_base + 5u]);
        s += dot4_twisted_i8(raw2.x >> 4, raw2.y >> 4, raw2.z >> 4, raw2.w >> 4, 15, (tw8 >> 6) & 1u, x4[xc_base + 6u]);
        s += dot4_twisted_i8(raw3.x >> 4, raw3.y >> 4, raw3.z >> 4, raw3.w >> 4, 15, (tw8 >> 7) & 1u, x4[xc_base + 7u]);
        acc += int64_t(s);
    }

    int64_t total = simd_sum_i64(acc);
    if (lane == 0u) {
        out[row] = total;
    }
}

// -----------------------------------------------------------------------------
// 6b. `H2-Twist` Simdgroup-Cooperative Dot Kernel (`K = 2`, 2.25 bpw, 72 B / 256 weights)
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_dot_k2_metal(
    device const uint8_t*      data   [[buffer(0)]],
    device const char4*        x4     [[buffer(1)]],
    device int64_t*            out    [[buffer(2)]],
    constant HTwistDotParams&  p      [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;

    const uint nb = p.num_blocks;
    const uint stride = p.block_stride;
    device const uint8_t* row_ptr = data + size_t(row) * nb * stride;

    const uint sb_off = lane >> 2;
    const uint g      = lane & 3u;

    int64_t acc = 0;
    for (uint b = sb_off; b < nb; b += 8u) {
        device const uint8_t* blk = row_ptr + size_t(b) * stride;
        uchar4 raw0 = *(device const uchar4*)(blk + g * 16u + 0u);
        uchar4 raw1 = *(device const uchar4*)(blk + g * 16u + 4u);
        uchar4 raw2 = *(device const uchar4*)(blk + g * 16u + 8u);
        uchar4 raw3 = *(device const uchar4*)(blk + g * 16u + 12u);
        uint tw16 = uint(blk[64u + g * 2u]) | (uint(blk[64u + g * 2u + 1u]) << 8);

        uint xc_base = b * 64u + g * 16u;
        int32_t s = 0;
        for (uint sh = 0u; sh < 4u; ++sh) {
            uint bit_sh = sh * 2u;
            uint tw4 = (tw16 >> (sh * 4u));
            s += dot4_twisted_i8((raw0.x >> bit_sh) & 3, (raw0.y >> bit_sh) & 3, (raw0.z >> bit_sh) & 3, (raw0.w >> bit_sh) & 3, 3, (tw4 >> 0) & 1u, x4[xc_base + sh * 4u + 0u]);
            s += dot4_twisted_i8((raw1.x >> bit_sh) & 3, (raw1.y >> bit_sh) & 3, (raw1.z >> bit_sh) & 3, (raw1.w >> bit_sh) & 3, 3, (tw4 >> 1) & 1u, x4[xc_base + sh * 4u + 1u]);
            s += dot4_twisted_i8((raw2.x >> bit_sh) & 3, (raw2.y >> bit_sh) & 3, (raw2.z >> bit_sh) & 3, (raw2.w >> bit_sh) & 3, 3, (tw4 >> 2) & 1u, x4[xc_base + sh * 4u + 2u]);
            s += dot4_twisted_i8((raw3.x >> bit_sh) & 3, (raw3.y >> bit_sh) & 3, (raw3.z >> bit_sh) & 3, (raw3.w >> bit_sh) & 3, 3, (tw4 >> 3) & 1u, x4[xc_base + sh * 4u + 3u]);
        }
        acc += int64_t(s);
    }

    int64_t total = simd_sum_i64(acc);
    if (lane == 0u) {
        out[row] = total;
    }
}

// -----------------------------------------------------------------------------
// 6c. `H3-Twist` Simdgroup-Cooperative Dot Kernel (`K = 3`, 3.25 bpw, 104 B / 256 weights)
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_dot_k3_metal(
    device const uint8_t*      data   [[buffer(0)]],
    device const char4*        x4     [[buffer(1)]],
    device int64_t*            out    [[buffer(2)]],
    constant HTwistDotParams&  p      [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;

    const uint nb = p.num_blocks;
    const uint stride = p.block_stride;
    device const uint8_t* row_ptr = data + size_t(row) * nb * stride;

    const uint sb_off = lane >> 2;
    const uint g      = lane & 3u;
    const uint h_half = g >> 1;
    const uint p_base = (g & 1u) * 4u;

    int64_t acc = 0;
    for (uint b = sb_off; b < nb; b += 8u) {
        device const uint8_t* blk = row_ptr + size_t(b) * stride;
        uchar4 raw0 = *(device const uchar4*)(blk + g * 16u + 0u);
        uchar4 raw1 = *(device const uchar4*)(blk + g * 16u + 4u);
        uchar4 raw2 = *(device const uchar4*)(blk + g * 16u + 8u);
        uchar4 raw3 = *(device const uchar4*)(blk + g * 16u + 12u);
        uchar4 qh0  = *(device const uchar4*)(blk + 64u + h_half * 16u + 0u);
        uchar4 qh1  = *(device const uchar4*)(blk + 64u + h_half * 16u + 4u);
        uchar4 qh2  = *(device const uchar4*)(blk + 64u + h_half * 16u + 8u);
        uchar4 qh3  = *(device const uchar4*)(blk + 64u + h_half * 16u + 12u);
        uint tw16 = uint(blk[96u + g * 2u]) | (uint(blk[96u + g * 2u + 1u]) << 8);

        uint xc_base = b * 64u + g * 16u;
        int32_t s = 0;
        for (uint sh = 0u; sh < 4u; ++sh) {
            uint bit_sh = sh * 2u;
            uint hb = p_base + sh;
            uint tw4 = (tw16 >> (sh * 4u));
            s += dot4_twisted_i8(
                ((raw0.x >> bit_sh) & 3) | (((qh0.x >> hb) & 1) << 2),
                ((raw0.y >> bit_sh) & 3) | (((qh0.y >> hb) & 1) << 2),
                ((raw0.z >> bit_sh) & 3) | (((qh0.z >> hb) & 1) << 2),
                ((raw0.w >> bit_sh) & 3) | (((qh0.w >> hb) & 1) << 2),
                7, (tw4 >> 0) & 1u, x4[xc_base + sh * 4u + 0u]);
            s += dot4_twisted_i8(
                ((raw1.x >> bit_sh) & 3) | (((qh1.x >> hb) & 1) << 2),
                ((raw1.y >> bit_sh) & 3) | (((qh1.y >> hb) & 1) << 2),
                ((raw1.z >> bit_sh) & 3) | (((qh1.z >> hb) & 1) << 2),
                ((raw1.w >> bit_sh) & 3) | (((qh1.w >> hb) & 1) << 2),
                7, (tw4 >> 1) & 1u, x4[xc_base + sh * 4u + 1u]);
            s += dot4_twisted_i8(
                ((raw2.x >> bit_sh) & 3) | (((qh2.x >> hb) & 1) << 2),
                ((raw2.y >> bit_sh) & 3) | (((qh2.y >> hb) & 1) << 2),
                ((raw2.z >> bit_sh) & 3) | (((qh2.z >> hb) & 1) << 2),
                ((raw2.w >> bit_sh) & 3) | (((qh2.w >> hb) & 1) << 2),
                7, (tw4 >> 2) & 1u, x4[xc_base + sh * 4u + 2u]);
            s += dot4_twisted_i8(
                ((raw3.x >> bit_sh) & 3) | (((qh3.x >> hb) & 1) << 2),
                ((raw3.y >> bit_sh) & 3) | (((qh3.y >> hb) & 1) << 2),
                ((raw3.z >> bit_sh) & 3) | (((qh3.z >> hb) & 1) << 2),
                ((raw3.w >> bit_sh) & 3) | (((qh3.w >> hb) & 1) << 2),
                7, (tw4 >> 3) & 1u, x4[xc_base + sh * 4u + 3u]);
        }
        acc += int64_t(s);
    }

    int64_t total = simd_sum_i64(acc);
    if (lane == 0u) {
        out[row] = total;
    }
}

// -----------------------------------------------------------------------------
// 6d. `H4-Twist` Simdgroup-Cooperative Fused G128 LLM Decode Kernel (`float` output)
// -----------------------------------------------------------------------------
kernel void twindragon_htwist_dot_k4_grouped_metal(
    device const uint8_t*             data         [[buffer(0)]],
    device const float*               group_scales [[buffer(1)]], // [rows * num_groups]
    device const char4*               x4           [[buffer(2)]],
    device const float*               x_scales     [[buffer(3)]], // [num_groups]
    device float*                     out          [[buffer(4)]],
    constant HTwistDotGroupedParams&  p            [[buffer(5)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;

    const uint nb = p.num_blocks;
    const uint stride = p.block_stride;
    device const uint8_t* row_ptr = data + size_t(row) * nb * stride;
    device const float* sc_row = group_scales + size_t(row) * p.num_groups;

    const uint sb_off = lane >> 3;
    const uint g      = lane & 7u;
    const uint half_g = g >> 2;

    float f_acc = 0.0f;
    for (uint b = sb_off; b < nb; b += 4u) {
        device const uint8_t* blk = row_ptr + size_t(b) * stride;
        uchar4 raw0 = *(device const uchar4*)(blk + g * 16u + 0u);
        uchar4 raw1 = *(device const uchar4*)(blk + g * 16u + 4u);
        uchar4 raw2 = *(device const uchar4*)(blk + g * 16u + 8u);
        uchar4 raw3 = *(device const uchar4*)(blk + g * 16u + 12u);
        uint tw8 = uint(blk[128u + g]);

        uint xc_base = b * 64u + g * 8u;
        int32_t s = 0;
        s += dot4_twisted_i8(raw0.x & 15, raw0.y & 15, raw0.z & 15, raw0.w & 15, 15, (tw8 >> 0) & 1u, x4[xc_base + 0u]);
        s += dot4_twisted_i8(raw1.x & 15, raw1.y & 15, raw1.z & 15, raw1.w & 15, 15, (tw8 >> 1) & 1u, x4[xc_base + 1u]);
        s += dot4_twisted_i8(raw2.x & 15, raw2.y & 15, raw2.z & 15, raw2.w & 15, 15, (tw8 >> 2) & 1u, x4[xc_base + 2u]);
        s += dot4_twisted_i8(raw3.x & 15, raw3.y & 15, raw3.z & 15, raw3.w & 15, 15, (tw8 >> 3) & 1u, x4[xc_base + 3u]);
        s += dot4_twisted_i8(raw0.x >> 4, raw0.y >> 4, raw0.z >> 4, raw0.w >> 4, 15, (tw8 >> 4) & 1u, x4[xc_base + 4u]);
        s += dot4_twisted_i8(raw1.x >> 4, raw1.y >> 4, raw1.z >> 4, raw1.w >> 4, 15, (tw8 >> 5) & 1u, x4[xc_base + 5u]);
        s += dot4_twisted_i8(raw2.x >> 4, raw2.y >> 4, raw2.z >> 4, raw2.w >> 4, 15, (tw8 >> 6) & 1u, x4[xc_base + 6u]);
        s += dot4_twisted_i8(raw3.x >> 4, raw3.y >> 4, raw3.z >> 4, raw3.w >> 4, 15, (tw8 >> 7) & 1u, x4[xc_base + 7u]);

        uint g_idx = b * 2u + half_g;
        f_acc = fma(float(s), sc_row[g_idx] * x_scales[g_idx], f_acc);
    }

    float total = simd_sum(f_acc);
    if (lane == 0u) {
        out[row] = total;
    }
}

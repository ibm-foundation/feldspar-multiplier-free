// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// Twindragon v0.2 CUDA Kernels (Bit-Exact 64-bit Integer Matrix-Vector Products)
//
// Contains three kernels sharing the exact same mathematical contract as the Rust reference:
//   1. twindragon_lutsm_tf_kernel       - Tail-free (T=0, 1 byte/chunk) multiplier-free select-add
//   2. twindragon_lutsm_factored_kernel - General (T=0..4) multiplier-free using beta^2 = 2i factoring
//   3. twindragon_dq1b_dp4a_kernel      - Tail-free (T=0, 1 byte/chunk) __dp4a dequant fair opponent
//
// All three return bit-identical int64_t results:
//   acc[r] = sum_{c=0}^{chunks-1} 2 * <2^{o_{rc}} V_{rc}, x_c>

#include <stdint.h>

#ifndef TWINDRAGON_GPU_TILE_CHUNKS
#define TWINDRAGON_GPU_TILE_CHUNKS 64
#endif

// Build the 24-entry sign-magnitude table (plus slot 24 = 0) for chunk x = (a, b, c, d).
// Uses only 20 additions/subtractions and shifts, ZERO multiplications.
__device__ __forceinline__ void build_table24_dev(int32_t a, int32_t b, int32_t c, int32_t d,
                                                  int32_t* __restrict__ t) {
    int32_t ab_p = a + b;
    int32_t ab_m = a - b;
    int32_t cd_p = c + d;
    int32_t cd_m = c - d;

    // Level 0 (twist 0): 2 * <u_m, x>
    t[0]  = a << 1;
    t[1]  = b << 1;
    t[2]  = c << 1;
    t[3]  = d << 1;
    t[4]  = ab_p + cd_p;
    t[5]  = ab_p + cd_m;
    t[6]  = ab_p - cd_m;
    t[7]  = ab_p - cd_p;
    t[8]  = ab_m + cd_p;
    t[9]  = ab_m + cd_m;
    t[10] = ab_m - cd_m;
    t[11] = ab_m - cd_p;

    // Level 1 (twist 1): 2 * <beta * u_m, x>
    t[12] = -(ab_p << 1);
    t[13] =   ab_m << 1;
    t[14] = -(cd_p << 1);
    t[15] =   cd_m << 1;
    t[16] = -((b + d) << 1);
    t[17] = -((b + c) << 1);
    t[18] =   (c - b) << 1;
    t[19] =   (d - b) << 1;
    t[20] = -((a + d) << 1);
    t[21] = -((a + c) << 1);
    t[22] =   (c - a) << 1;
    t[23] =   (d - a) << 1;

    t[24] = 0;
}

// -----------------------------------------------------------------------------
// 1. Tail-free (T=0, 1 byte/chunk) multiplier-free select-add CUDA kernel.
//    - 1 thread per output row, CTA of 256 threads (recommended).
//    - Cooperative shared-memory table build: 64 * 25 * 4 = 6.4 KiB SMEM.
//    - Vectorized uint32_t loads (4 code bytes / 16 weights per load).
//    - Zero decoded cache in global memory: reads ONLY 1 byte/chunk + x.
// -----------------------------------------------------------------------------
extern "C" __global__ void twindragon_lutsm_tf_kernel(
    const uint8_t* __restrict__ codes,  // [rows * chunks] row-major LutSmCode bytes
    const int32_t* __restrict__ x,      // [chunks * 4]
    int64_t* __restrict__ out,          // [rows]
    int32_t rows,
    int32_t chunks
) {
    // Pad stride to 25 (odd) to minimize 32-bank shared memory conflicts!
    __shared__ int32_t s_table[TWINDRAGON_GPU_TILE_CHUNKS][25];

    const int32_t tid = threadIdx.x;
    const int32_t bdim = blockDim.x;
    const int32_t row = blockIdx.x * bdim + tid;

    int64_t acc = 0;

    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);

        // Cooperative build of 24-entry chunk tables in SMEM.
        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int32_t c = c0 + k;
            const int4 xc = reinterpret_cast<const int4*>(x)[c];
            build_table24_dev(xc.x, xc.y, xc.z, xc.w, s_table[k]);
        }
        __syncthreads();

        if (row < rows) {
            const uint8_t* row_ptr = codes + static_cast<size_t>(row) * chunks + c0;
            int32_t k = 0;
            // Fast vectorized path: 4 code bytes at a time when aligned
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u) {
                const uint32_t* wptr = reinterpret_cast<const uint32_t*>(row_ptr);
                for (; k + 4 <= tile_len; k += 4) {
                    uint32_t word = wptr[k >> 2];
                    #pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        uint32_t code = (word >> (lane * 8)) & 0xFFu;
                        uint32_t mag  = code & 0x1Fu;
                        int32_t  sign = static_cast<int32_t>((code >> 5) & 1u);
                        uint32_t oct  = code >> 6;
                        int32_t  raw  = s_table[k + lane][mag];
                        int32_t  mask = -sign;
                        int32_t  val  = (raw ^ mask) - mask;
                        acc += static_cast<int64_t>(val) << oct;
                    }
                }
            }
            for (; k < tile_len; ++k) {
                uint32_t code = row_ptr[k];
                uint32_t mag  = code & 0x1Fu;
                int32_t  sign = static_cast<int32_t>((code >> 5) & 1u);
                uint32_t oct  = code >> 6;
                int32_t  raw  = s_table[k][mag];
                int32_t  mask = -sign;
                int32_t  val  = (raw ^ mask) - mask;
                acc += static_cast<int64_t>(val) << oct;
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 2. General tail-length (T=0..4) factored CUDA kernel.
//    Uses the EXACT same 6.4 KiB 24-entry SMEM table via beta^2 = 2i factoring!
//    - octaves: [rows * chunks] (0..3)
//    - terms:   [rows * chunks * max_terms] packed [shift_q:2 | sign:1 | mag24:5]
// -----------------------------------------------------------------------------
extern "C" __global__ void twindragon_lutsm_factored_kernel(
    const uint8_t* __restrict__ octaves,
    const uint8_t* __restrict__ terms,
    const int32_t* __restrict__ x,
    int64_t* __restrict__ out,
    int32_t rows,
    int32_t chunks,
    int32_t max_terms
) {
    __shared__ int32_t s_table[TWINDRAGON_GPU_TILE_CHUNKS][25];

    const int32_t tid = threadIdx.x;
    const int32_t bdim = blockDim.x;
    const int32_t row = blockIdx.x * bdim + tid;

    int64_t acc = 0;

    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);

        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int32_t c = c0 + k;
            const int4 xc = reinterpret_cast<const int4*>(x)[c];
            build_table24_dev(xc.x, xc.y, xc.z, xc.w, s_table[k]);
        }
        __syncthreads();

        if (row < rows) {
            const uint8_t* oct_row = octaves + static_cast<size_t>(row) * chunks + c0;
            const uint8_t* trm_row = terms + (static_cast<size_t>(row) * chunks + c0) * max_terms;
            for (int32_t k = 0; k < tile_len; ++k) {
                int64_t sym_sum = 0;
                const uint8_t* tp = trm_row + k * max_terms;
                for (int32_t ti = 0; ti < max_terms; ++ti) {
                    uint32_t byte    = tp[ti];
                    uint32_t mag     = byte & 0x1Fu;
                    int32_t  sign    = static_cast<int32_t>((byte >> 5) & 1u);
                    uint32_t shift_q = byte >> 6;
                    int32_t  raw     = s_table[k][mag];
                    int32_t  mask    = -sign;
                    int32_t  val     = (raw ^ mask) - mask;
                    sym_sum += static_cast<int64_t>(val) << shift_q;
                }
                acc += sym_sum << oct_row[k];
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 3. Tail-free 1-byte/chunk dequant fair opponent for CUDA (`__dp4a` for 8-bit x).
//    - c_decode_i8[256] holds packed int8x4 weights (same table as PERMTF_DECODE_I8).
//    - Reads ONLY 1 byte/chunk from global memory, decodes via constant/L1 cache,
//      and executes hardware __dp4a when activations fit in int8.
// -----------------------------------------------------------------------------
__constant__ int32_t c_permtf_decode_i8[256];

extern "C" __global__ void twindragon_dq1b_dp4a_i8_kernel(
    const uint8_t* __restrict__ codes,  // [rows * chunks] PermTfCode bytes
    const int32_t* __restrict__ x_i8x4, // [chunks] packed int8x4 activations (|x_i| <= 127)
    int64_t* __restrict__ out,          // [rows]
    int32_t rows,
    int32_t chunks
) {
    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const uint8_t* row_ptr = codes + static_cast<size_t>(row) * chunks;
    int64_t acc = 0;

    // Tile by 256 chunks so int32 dot accumulator never overflows (256 * 4 * 16 * 127 = 2.08M).
    for (int32_t c0 = 0; c0 < chunks; c0 += 256) {
        const int32_t c_end = min(c0 + 256, chunks);
        int32_t local_acc = 0;
        for (int32_t c = c0; c < c_end; ++c) {
            int32_t w_packed = c_permtf_decode_i8[row_ptr[c]];
            local_acc = __dp4a(w_packed, x_i8x4[c], local_acc);
        }
        acc += static_cast<int64_t>(local_acc);
    }

    out[row] = acc;
}

// -----------------------------------------------------------------------------
// 4. Bit-Packed T=2 (1.50 B/chunk = 3.0 bpw) & T=4 (2.00 B/chunk = 4.0 bpw)
//    CUDA Pair-Table Kernels (Multiplier-Free Select-Add in Shared Memory!)
//
//    T=2: V = 2 * beta^t (i*u) + beta^t (beta d1 + d0)   -> 2 SMEM lookups/chunk
//    T=4: V = -4 * beta^t u + 2 * beta^t i(beta d3 + d2) + beta^t (beta d1 + d0)
//                                                        -> 3 SMEM lookups/chunk
//    Total SMEM per CTA (64 chunks):
//      T=2: 64 * (25 + 32) * 4 = 14.6 KiB
//      T=4: 64 * (25 + 32 + 32) * 4 = 22.8 KiB  (fits cleanly on every GPU!)
// -----------------------------------------------------------------------------

__device__ __forceinline__ int32_t eval_unit_t24_dev(const int32_t* t24, int twist, int unit) {
    return (unit >= 12) ? -t24[twist * 12 + (unit - 12)] : t24[twist * 12 + unit];
}

__device__ __forceinline__ void build_tail2_dev(const int32_t* t24, int32_t* tail, int32_t* tail_i) {
    // MUL_I_PERM for digits 1, 2, 3 (units 0, 4, 5):
    // i * (2,0,0,0)  = (0,2,0,0)   -> unit 1
    // i * (1,1,1,1)  = (-1,1,-1,1) -> -unit 9  (unit 21)
    // i * (1,1,1,-1) = (-1,1,1,1)  -> -unit 8  (unit 20)
    const int iu[4] = { 0, 1, 21, 20 };

    int32_t l0[4] = { 0, t24[0],  t24[4],  t24[5]  };
    int32_t l1[4] = { 0, t24[12], t24[16], t24[17] };
    int32_t l2[4] = {
        0,
        eval_unit_t24_dev(t24, 0, iu[1]) << 1,
        eval_unit_t24_dev(t24, 0, iu[2]) << 1,
        eval_unit_t24_dev(t24, 0, iu[3]) << 1,
    };

    #pragma unroll
    for (int d1 = 0; d1 < 4; ++d1) {
        #pragma unroll
        for (int d0 = 0; d0 < 4; ++d0) {
            int nib = (d1 << 2) | d0;
            tail[nib]      = l1[d1] + l0[d0];
            tail[16 + nib] = l2[d1] + l1[d0];
        }
    }

    if (tail_i != nullptr) {
        int32_t id_l0[4] = {
            0,
            eval_unit_t24_dev(t24, 0, iu[1]),
            eval_unit_t24_dev(t24, 0, iu[2]),
            eval_unit_t24_dev(t24, 0, iu[3]),
        };
        int32_t id_l1[4] = {
            0,
            eval_unit_t24_dev(t24, 1, iu[1]),
            eval_unit_t24_dev(t24, 1, iu[2]),
            eval_unit_t24_dev(t24, 1, iu[3]),
        };
        int32_t neg_2_l0[4] = { 0, -(t24[0] << 1), -(t24[4] << 1), -(t24[5] << 1) };

        #pragma unroll
        for (int d3 = 0; d3 < 4; ++d3) {
            #pragma unroll
            for (int d2 = 0; d2 < 4; ++d2) {
                int nib = (d3 << 2) | d2;
                tail_i[nib]      = id_l1[d3] + id_l0[d2];
                tail_i[16 + nib] = neg_2_l0[d3] + id_l1[d2];
            }
        }
    }
}

extern "C" __global__ void twindragon_packed_t2_kernel(
    const uint8_t* __restrict__ u_bytes,   // [rows * chunks] (1.0 B/chunk)
    const uint8_t* __restrict__ nib_bytes, // [rows * ceil(chunks/2)] (0.5 B/chunk)
    const int32_t* __restrict__ x,
    int64_t* __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    __shared__ int32_t s_u[TWINDRAGON_GPU_TILE_CHUNKS][25];
    __shared__ int32_t s_t[TWINDRAGON_GPU_TILE_CHUNKS][33];

    const int32_t tid = threadIdx.x;
    const int32_t bdim = blockDim.x;
    const int32_t row = blockIdx.x * bdim + tid;
    const int32_t nib_stride = (chunks + 1) >> 1;

    int64_t acc = 0;
    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);
        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int4 xc = reinterpret_cast<const int4*>(x)[c0 + k];
            build_table24_dev(xc.x, xc.y, xc.z, xc.w, s_u[k]);
            build_tail2_dev(s_u[k], s_t[k], nullptr);
        }
        __syncthreads();

        if (row < rows) {
            const uint8_t* ur = u_bytes + static_cast<size_t>(row) * chunks + c0;
            const uint8_t* nr = nib_bytes + static_cast<size_t>(row) * nib_stride + (c0 >> 1);
            for (int32_t k = 0; k < tile_len; ++k) {
                uint32_t ub   = ur[k];
                uint32_t nb   = nr[k >> 1];
                uint32_t nib  = (k & 1) ? (nb >> 4) : (nb & 0x0Fu);
                uint32_t mag  = ub & 0x1Fu;
                int32_t  sign = static_cast<int32_t>((ub >> 5) & 1u);
                uint32_t oct  = ub >> 6;
                uint32_t tw   = (mag >= 12u) ? 16u : 0u;
                int32_t  raw  = s_u[k][mag];
                int32_t  mask = -sign;
                int32_t  uval = (raw ^ mask) - mask;
                int64_t  sum  = (static_cast<int64_t>(uval) << 1) + static_cast<int64_t>(s_t[k][tw | nib]);
                acc += sum << oct;
            }
        }
        __syncthreads();
    }
    if (row < rows) out[row] = acc;
}

extern "C" __global__ void twindragon_packed_t4_kernel(
    const uint8_t* __restrict__ u_bytes,    // [rows * chunks] (1.0 B/chunk)
    const uint8_t* __restrict__ tail_bytes, // [rows * chunks] (1.0 B/chunk)
    const int32_t* __restrict__ x,
    int64_t* __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    __shared__ int32_t s_u[TWINDRAGON_GPU_TILE_CHUNKS][25];
    __shared__ int32_t s_t[TWINDRAGON_GPU_TILE_CHUNKS][33];
    __shared__ int32_t s_ti[TWINDRAGON_GPU_TILE_CHUNKS][33];

    const int32_t tid = threadIdx.x;
    const int32_t bdim = blockDim.x;
    const int32_t row = blockIdx.x * bdim + tid;

    int64_t acc = 0;
    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);
        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int4 xc = reinterpret_cast<const int4*>(x)[c0 + k];
            build_table24_dev(xc.x, xc.y, xc.z, xc.w, s_u[k]);
            build_tail2_dev(s_u[k], s_t[k], s_ti[k]);
        }
        __syncthreads();

        if (row < rows) {
            const uint8_t* ur = u_bytes + static_cast<size_t>(row) * chunks + c0;
            const uint8_t* tr = tail_bytes + static_cast<size_t>(row) * chunks + c0;
            for (int32_t k = 0; k < tile_len; ++k) {
                uint32_t ub   = ur[k];
                uint32_t tb   = tr[k];
                uint32_t mag  = ub & 0x1Fu;
                int32_t  sign = static_cast<int32_t>((ub >> 5) & 1u);
                uint32_t oct  = ub >> 6;
                uint32_t tw   = (mag >= 12u) ? 16u : 0u;
                int32_t  raw  = s_u[k][mag];
                int32_t  mask = -sign;
                int32_t  uval = (raw ^ mask) - mask;
                int64_t  sum  = (static_cast<int64_t>(uval) << 2)
                              + (static_cast<int64_t>(s_ti[k][tw | (tb >> 4)]) << 1)
                              + static_cast<int64_t>(s_t[k][tw | (tb & 0x0Fu)]);
                acc += sum << oct;
            }
        }
        __syncthreads();
    }
    if (row < rows) out[row] = acc;
}

// -----------------------------------------------------------------------------
// 5. Twindragon v0.2 H-Twist CUDA Kernel (K = 2, 3, 4: 2.25 / 3.25 / 4.25 bpw)
//    - Single 16-entry SMEM table per chunk (`64 * 17 * 4 = 4.35 KiB` SMEM —
//      3x smaller SMEM than T=2 and 5x smaller than T=4!)
//    - Zero multiplications, zero variable shifts, zero blends!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void build_htwist_table16_dev(int32_t a, int32_t b, int32_t c, int32_t d,
                                                         int32_t* __restrict__ t) {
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

template <int K_BITS>
__device__ __forceinline__ int64_t eval_htwist_chunk(
    const int32_t* __restrict__ t16,
    uint32_t tw_off,
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3
) {
    auto term = [&](uint32_t nib) -> int64_t {
        int32_t raw  = t16[tw_off | (nib & 7u)];
        int32_t mask = -static_cast<int32_t>((nib >> 3) & 1u);
        return static_cast<int64_t>((raw ^ mask) - mask);
    };
    int64_t s = term(n0) + (term(n1) << 1);
    if constexpr (K_BITS >= 3) s += (term(n2) << 2);
    if constexpr (K_BITS == 4) s += (term(n3) << 3);
    return s;
}

// H4-Twist CUDA kernel (4.25 bpw = 2.125 B/chunk, 131,072 collision-free Hurwitz vectors)
extern "C" __global__ void twindragon_htwist_k4_kernel(
    const uint16_t* __restrict__ nibs16,  // [rows * chunks] packed (n3<<12 | n2<<8 | n1<<4 | n0)
    const uint8_t*  __restrict__ twists,  // [rows * ceil(chunks/8)] 1 bit per chunk
    const int32_t*  __restrict__ x,
    int64_t* __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    __shared__ int32_t s_t16[TWINDRAGON_GPU_TILE_CHUNKS][17]; // 4.35 KiB SMEM, odd stride avoids bank conflicts

    const int32_t tid = threadIdx.x;
    const int32_t bdim = blockDim.x;
    const int32_t row = blockIdx.x * bdim + tid;
    const int32_t tw_stride = (chunks + 7) >> 3;

    int64_t acc = 0;
    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);
        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int4 xc = reinterpret_cast<const int4*>(x)[c0 + k];
            build_htwist_table16_dev(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        __syncthreads();

        if (row < rows) {
            const uint16_t* nr = nibs16 + static_cast<size_t>(row) * chunks + c0;
            const uint8_t*  tr = twists + static_cast<size_t>(row) * tw_stride + (c0 >> 3);
            for (int32_t k = 0; k < tile_len; ++k) {
                uint32_t w = nr[k];
                uint32_t tw = (tr[k >> 3] >> (k & 7)) & 1u;
                acc += eval_htwist_chunk<4>(
                    s_t16[k], tw << 3,
                    w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu
                );
            }
        }
        __syncthreads();
    }
    if (row < rows) out[row] = acc;
}

// -----------------------------------------------------------------------------
// 6. Zero-Copy Warp-Coalesced `HTwistBlockedMatrix` CUDA Kernels (K = 2, 3, 4)
//    - Reads the EXACT same 32-row blocked (`nibs`, `twists`) buffers produced by
//      Rust `HTwistBlockedMatrix` and Apple Silicon `metal/twindragon_htwist.metal`!
//    - Every 32-row block maps 1-to-1 onto a 32-thread CUDA warp:
//        lane = row & 31 reads nibs[... + lane] in one coalesced 32B transaction,
//        and all 32 warp lanes broadcast ONE uniform uint32_t twist mask!
//    - Shared memory: 64 * 17 * 4 = 4.35 KiB (odd stride avoids 32-bank conflicts).
//    - ZERO integer multiply instructions, 100% bit-exact int64_t outputs.
// -----------------------------------------------------------------------------
template <int K_BITS>
__device__ __forceinline__ int64_t eval_htwist_blocked_chunk_i64(
    const uint8_t* __restrict__ nib_blk,
    const int32_t* __restrict__ t16,
    uint32_t tw_off,
    int32_t c,
    uint32_t lane
) {
    if constexpr (K_BITS == 2) {
        uint32_t n01 = nib_blk[static_cast<size_t>(c) * 32u + lane];
        return eval_htwist_chunk<2>(t16, tw_off, n01 & 0xFu, n01 >> 4, 0u, 0u);
    } else if constexpr (K_BITS == 3) {
        uint32_t pair   = static_cast<uint32_t>(c) >> 1;
        uint32_t is_odd = static_cast<uint32_t>(c) & 1u;
        size_t   p_off  = static_cast<size_t>(pair) * 3u * 32u;
        uint32_t n01    = nib_blk[p_off + is_odd * 32u + lane];
        uint32_t n2p    = nib_blk[p_off + 2u * 32u + lane];
        uint32_t n2     = is_odd ? (n2p >> 4) : (n2p & 0xFu);
        return eval_htwist_chunk<3>(t16, tw_off, n01 & 0xFu, n01 >> 4, n2, 0u);
    } else {
        uint32_t n01 = nib_blk[static_cast<size_t>(2 * c) * 32u + lane];
        uint32_t n23 = nib_blk[static_cast<size_t>(2 * c + 1) * 32u + lane];
        return eval_htwist_chunk<4>(t16, tw_off, n01 & 0xFu, n01 >> 4, n23 & 0xFu, n23 >> 4);
    }
}

template <int K_BITS>
__device__ __forceinline__ int32_t eval_htwist_blocked_chunk_i32(
    const uint8_t* __restrict__ nib_blk,
    const int32_t* __restrict__ t16,
    uint32_t tw_off,
    int32_t c,
    uint32_t lane
) {
    auto term = [&](uint32_t nib) -> int32_t {
        int32_t raw  = t16[tw_off | (nib & 7u)];
        int32_t mask = -static_cast<int32_t>((nib >> 3) & 1u);
        return (raw ^ mask) - mask;
    };
    if constexpr (K_BITS == 2) {
        uint32_t n01 = nib_blk[static_cast<size_t>(c) * 32u + lane];
        return term(n01 & 0xFu) + (term(n01 >> 4) << 1);
    } else if constexpr (K_BITS == 3) {
        uint32_t pair   = static_cast<uint32_t>(c) >> 1;
        uint32_t is_odd = static_cast<uint32_t>(c) & 1u;
        size_t   p_off  = static_cast<size_t>(pair) * 3u * 32u;
        uint32_t n01    = nib_blk[p_off + is_odd * 32u + lane];
        uint32_t n2p    = nib_blk[p_off + 2u * 32u + lane];
        uint32_t n2     = is_odd ? (n2p >> 4) : (n2p & 0xFu);
        return term(n01 & 0xFu) + (term(n01 >> 4) << 1) + (term(n2) << 2);
    } else {
        uint32_t n01 = nib_blk[static_cast<size_t>(2 * c) * 32u + lane];
        uint32_t n23 = nib_blk[static_cast<size_t>(2 * c + 1) * 32u + lane];
        return term(n01 & 0xFu)
             + (term(n01 >> 4) << 1)
             + (term(n23 & 0xFu) << 2)
             + (term(n23 >> 4) << 3);
    }
}

template <int K_BITS>
__device__ __forceinline__ void htwist_blocked_impl(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const int32_t*  __restrict__ x,
    int64_t*        __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    __shared__ int32_t s_t16[TWINDRAGON_GPU_TILE_CHUNKS][17];

    const int32_t  tid  = threadIdx.x;
    const int32_t  bdim = blockDim.x;
    const int32_t  row  = blockIdx.x * bdim + tid;
    const uint32_t blk  = static_cast<uint32_t>(row) >> 5;
    const uint32_t lane = static_cast<uint32_t>(row) & 31u;

    const size_t planes = (K_BITS == 2) ? static_cast<size_t>(chunks)
                        : (K_BITS == 3) ? static_cast<size_t>((chunks + 1) >> 1) * 3u
                                        : static_cast<size_t>(chunks) * 2u;

    const uint8_t*  nib_blk = nibs   + static_cast<size_t>(blk) * planes * 32u;
    const uint32_t* tw_blk  = twists + static_cast<size_t>(blk) * static_cast<size_t>(chunks);

    int64_t acc = 0;
    for (int32_t c0 = 0; c0 < chunks; c0 += TWINDRAGON_GPU_TILE_CHUNKS) {
        const int32_t tile_len = min(TWINDRAGON_GPU_TILE_CHUNKS, chunks - c0);
        for (int32_t k = tid; k < tile_len; k += bdim) {
            const int4 xc = reinterpret_cast<const int4*>(x)[c0 + k];
            build_htwist_table16_dev(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        __syncthreads();

        if (row < rows) {
            for (int32_t k = 0; k < tile_len; ++k) {
                const int32_t  c      = c0 + k;
                const uint32_t tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                acc += eval_htwist_blocked_chunk_i64<K_BITS>(nib_blk, s_t16[k], tw_off, c, lane);
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        out[row] = acc;
    }
}

extern "C" __global__ void twindragon_htwist_k2_blocked_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const int32_t*  __restrict__ x,
    int64_t*        __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    htwist_blocked_impl<2>(nibs, twists, x, out, rows, chunks);
}

extern "C" __global__ void twindragon_htwist_k3_blocked_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const int32_t*  __restrict__ x,
    int64_t*        __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    htwist_blocked_impl<3>(nibs, twists, x, out, rows, chunks);
}

extern "C" __global__ void twindragon_htwist_k4_blocked_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const int32_t*  __restrict__ x,
    int64_t*        __restrict__ out,
    int32_t rows,
    int32_t chunks
) {
    htwist_blocked_impl<4>(nibs, twists, x, out, rows, chunks);
}

// -----------------------------------------------------------------------------
// 7. Fused LLM Decode CUDA Kernels: `H-Twist` with Per-Group Scale Flush (`K = 2, 3, 4`)
//    Directly consumes Rust `HTwistGroupedMatrix` (`nibs`, `twists`, `group_scales`)!
//    Requires `group_chunks <= TWINDRAGON_GPU_TILE_CHUNKS` (e.g., 32 chunks = 128 weights).
// -----------------------------------------------------------------------------
template <int K_BITS>
__device__ __forceinline__ void htwist_grouped_impl(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const float*    __restrict__ group_scales,
    const int32_t*  __restrict__ x_int,
    const float*    __restrict__ x_scales,
    float*          __restrict__ out,
    int32_t rows,
    int32_t chunks,
    int32_t group_chunks,
    int32_t num_groups
) {
    __shared__ int32_t s_t16[TWINDRAGON_GPU_TILE_CHUNKS][17];

    const int32_t  tid  = threadIdx.x;
    const int32_t  bdim = blockDim.x;
    const int32_t  row  = blockIdx.x * bdim + tid;
    const uint32_t blk  = static_cast<uint32_t>(row) >> 5;
    const uint32_t lane = static_cast<uint32_t>(row) & 31u;

    const size_t planes = (K_BITS == 2) ? static_cast<size_t>(chunks)
                        : (K_BITS == 3) ? static_cast<size_t>((chunks + 1) >> 1) * 3u
                                        : static_cast<size_t>(chunks) * 2u;

    const uint8_t*  nib_blk = nibs   + static_cast<size_t>(blk) * planes * 32u;
    const uint32_t* tw_blk  = twists + static_cast<size_t>(blk) * static_cast<size_t>(chunks);

    float f_acc = 0.0f;
    for (int32_t g = 0; g < num_groups; ++g) {
        const int32_t c0 = g * group_chunks;
        for (int32_t k = tid; k < group_chunks; k += bdim) {
            const int4 xc = reinterpret_cast<const int4*>(x_int)[c0 + k];
            build_htwist_table16_dev(xc.x, xc.y, xc.z, xc.w, s_t16[k]);
        }
        __syncthreads();

        if (row < rows) {
            int32_t g_acc = 0;
            for (int32_t k = 0; k < group_chunks; ++k) {
                const int32_t  c      = c0 + k;
                const uint32_t tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
                g_acc += eval_htwist_blocked_chunk_i32<K_BITS>(nib_blk, s_t16[k], tw_off, c, lane);
            }
            const float w_scale =
                group_scales[(static_cast<size_t>(blk) * num_groups + g) * 32u + lane];
            f_acc = fmaf(static_cast<float>(g_acc), w_scale * x_scales[g], f_acc);
        }
        __syncthreads();
    }

    if (row < rows) {
        out[row] = f_acc;
    }
}

extern "C" __global__ void twindragon_htwist_k2_grouped_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const float*    __restrict__ group_scales,
    const int32_t*  __restrict__ x_int,
    const float*    __restrict__ x_scales,
    float*          __restrict__ out,
    int32_t rows,
    int32_t chunks,
    int32_t group_chunks,
    int32_t num_groups
) {
    htwist_grouped_impl<2>(nibs, twists, group_scales, x_int, x_scales, out, rows, chunks, group_chunks, num_groups);
}

extern "C" __global__ void twindragon_htwist_k3_grouped_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const float*    __restrict__ group_scales,
    const int32_t*  __restrict__ x_int,
    const float*    __restrict__ x_scales,
    float*          __restrict__ out,
    int32_t rows,
    int32_t chunks,
    int32_t group_chunks,
    int32_t num_groups
) {
    htwist_grouped_impl<3>(nibs, twists, group_scales, x_int, x_scales, out, rows, chunks, group_chunks, num_groups);
}

extern "C" __global__ void twindragon_htwist_k4_grouped_kernel(
    const uint8_t*  __restrict__ nibs,
    const uint32_t* __restrict__ twists,
    const float*    __restrict__ group_scales,
    const int32_t*  __restrict__ x_int,
    const float*    __restrict__ x_scales,
    float*          __restrict__ out,
    int32_t rows,
    int32_t chunks,
    int32_t group_chunks,
    int32_t num_groups
) {
    htwist_grouped_impl<4>(nibs, twists, group_scales, x_int, x_scales, out, rows, chunks, group_chunks, num_groups);
}

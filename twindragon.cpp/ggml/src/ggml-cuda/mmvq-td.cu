// Fused warp-shuffle RHT-64 matrix-vector multiplication kernels for the Twindragon
// weight types (TD_H1..TD_H5, TD_F24, TD_F600, TD_C2G_O15, TD_C3G_O15).
// Supports both dense MUL_MAT (ncols_dst in 1..8) and routed MoE MUL_MAT_ID (ncols_dst in 1..8),
// with F32 or BF16 activations and F32 or BF16 outputs.

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "mmvq-td.cuh"

#include <algorithm>
#include <cstdint>

template <ggml_type type>
struct td_block_traits;

template <> struct td_block_traits<GGML_TYPE_TD_H1>   { using block_t = block_td_h1;   };
template <> struct td_block_traits<GGML_TYPE_TD_F24>  { using block_t = block_td_f24;  };
template <> struct td_block_traits<GGML_TYPE_TD_F600> { using block_t = block_td_f600; };
template <> struct td_block_traits<GGML_TYPE_TD_C2G_O15> { using block_t = block_td_c2g_o15; };
template <> struct td_block_traits<GGML_TYPE_TD_C3G_O15> { using block_t = block_td_c3g_o15; };
template <> struct td_block_traits<GGML_TYPE_TD_H2>   { using block_t = block_td_h2;   };
template <> struct td_block_traits<GGML_TYPE_TD_H3>   { using block_t = block_td_h3;   };
template <> struct td_block_traits<GGML_TYPE_TD_H4>   { using block_t = block_td_h4;   };
template <> struct td_block_traits<GGML_TYPE_TD_H5>   { using block_t = block_td_h5;   };

template <ggml_type type>
static __device__ __forceinline__ void td_unpack_pair_block(
        const typename td_block_traits<type>::block_t & xb, const int s, const int lane, int & w0, int & w1) {
    if constexpr (type == GGML_TYPE_TD_H1) {
        td_htwist_unpack_pair<1>(xb.qs, xb.tw, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_H2) {
        td_htwist_unpack_pair<2>(xb.qs, xb.tw, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_H3) {
        td_htwist_unpack_pair<3>(xb.qs, xb.tw, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_H4) {
        td_htwist_unpack_pair<4>(xb.qs, xb.tw, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_H5) {
        td_htwist_unpack_pair<5>(xb.qs, xb.tw, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_F24) {
        td_f24_unpack_pair(xb.qs, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_F600) {
        td_f600_unpack_pair(xb.qs, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_C2G_O15) {
        td_c2g_o15_unpack_pair(xb.qs, s, lane, w0, w1);
    } else if constexpr (type == GGML_TYPE_TD_C3G_O15) {
        td_c3g_o15_unpack_pair(xb.qs, s, lane, w0, w1);
    }
}

static __device__ __forceinline__ void td_load_src1_pair(
        const void * vy, const ggml_type type_src1, const int64_t elem_offset, float & x0, float & x1) {
    if (type_src1 == GGML_TYPE_F32) {
        const float * yf = (const float *) vy + elem_offset;
        x0 = yf[0];
        x1 = yf[1];
    } else {
        const nv_bfloat16 * yb = (const nv_bfloat16 *) vy + elem_offset;
        x0 = __bfloat162float(yb[0]);
        x1 = __bfloat162float(yb[1]);
    }
}

static __device__ __forceinline__ void td_store_dst_scalar(
        void * dst, const ggml_type type_dst, const int64_t elem_offset, const float val) {
    if (type_dst == GGML_TYPE_F32) {
        ((float *) dst)[elem_offset] = val;
    } else {
        ((nv_bfloat16 *) dst)[elem_offset] = ggml_cuda_cast<nv_bfloat16>(val);
    }
}

// Dense MUL_MAT kernel: 4 warps split K across 256-weight super-blocks for `nrows_per_block` output rows.
// Each warp loads a 64-float activation sub-block for all `ncols_dst` columns, rotates via 6-stage
// warp-shuffle forward RHT-64 in registers, and dots against all `nrows_per_block` rows.
template <ggml_type type, int ncols_dst, int nrows_per_block>
static __global__ void mul_mat_vec_td(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        void * __restrict__ dst,
        const ggml_type type_src1,
        const ggml_type type_dst,
        const int64_t nb,
        const int64_t nrows_x,
        const int64_t stride_row_x,
        const int64_t stride_col_y,
        const int64_t stride_col_dst,
        const int64_t nchannels_dst,
        const int64_t channel_ratio,
        const int64_t stride_channel_x,
        const int64_t stride_channel_y,
        const int64_t stride_channel_dst,
        const int64_t nsamples_dst,
        const int64_t sample_ratio,
        const int64_t stride_sample_x,
        const int64_t stride_sample_y,
        const int64_t stride_sample_dst) {
    using block_t = typename td_block_traits<type>::block_t;
    constexpr int NWARPS = 4;

    const int lane    = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..3
    const int64_t row0 = (int64_t) blockIdx.x * nrows_per_block;

    __shared__ float smem[NWARPS][nrows_per_block][ncols_dst];

    for (int64_t sample_dst = blockIdx.z; sample_dst < nsamples_dst; sample_dst += gridDim.z) {
        const int64_t sample_x = sample_dst / sample_ratio;
        for (int64_t channel_dst = blockIdx.y; channel_dst < nchannels_dst; channel_dst += gridDim.y) {
            const int64_t channel_x = channel_dst / channel_ratio;

            const block_t * x_base = ((const block_t *) vx) + sample_x * stride_sample_x + channel_x * stride_channel_x;
            const int64_t   y_base = sample_dst * stride_sample_y + channel_dst * stride_channel_y;

            float acc[nrows_per_block][ncols_dst];
#pragma unroll
            for (int r = 0; r < nrows_per_block; ++r) {
#pragma unroll
                for (int c = 0; c < ncols_dst; ++c) {
                    acc[r][c] = 0.0f;
                }
            }

            for (int64_t ib = warp_id; ib < nb; ib += NWARPS) {
                float d0[nrows_per_block];
                float d1[nrows_per_block];
#pragma unroll
                for (int r = 0; r < nrows_per_block; ++r) {
                    if (row0 + r < nrows_x) {
                        const block_t & xb = x_base[(row0 + r) * stride_row_x + ib];
                        d0[r] = __half2float(xb.d[0]);
                        d1[r] = __half2float(xb.d[1]);
                    } else {
                        d0[r] = 0.0f;
                        d1[r] = 0.0f;
                    }
                }

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float x0[ncols_dst];
                    float x1[ncols_dst];
                    const int64_t k_off = ib * QK_TD + s * 64 + 2 * lane;
#pragma unroll
                    for (int c = 0; c < ncols_dst; ++c) {
                        td_load_src1_pair(vy, type_src1, y_base + c * stride_col_y + k_off, x0[c], x1[c]);
                        td_rht64_forward_warp(x0[c], x1[c], lane);
                    }

#pragma unroll
                    for (int r = 0; r < nrows_per_block; ++r) {
                        if (row0 + r < nrows_x) {
                            const block_t & xb = x_base[(row0 + r) * stride_row_x + ib];
                            int w0, w1;
                            td_unpack_pair_block<type>(xb, s, lane, w0, w1);
                            const float d   = (s < 2) ? d0[r] : d1[r];
                            const float fw0 = d * (float) w0;
                            const float fw1 = d * (float) w1;
#pragma unroll
                            for (int c = 0; c < ncols_dst; ++c) {
                                acc[r][c] = fmaf(fw0, x0[c], fmaf(fw1, x1[c], acc[r][c]));
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < nrows_per_block; ++r) {
#pragma unroll
                for (int c = 0; c < ncols_dst; ++c) {
                    const float sum = warp_reduce_sum<WARP_SIZE>(acc[r][c]);
                    if (lane == 0) {
                        smem[warp_id][r][c] = sum;
                    }
                }
            }

            __syncthreads();

            constexpr int n_out = nrows_per_block * ncols_dst;
            static_assert(n_out <= WARP_SIZE, "n_out must fit within one warp");
            if (warp_id == 0 && lane < n_out) {
                const int r = lane / ncols_dst;
                const int c = lane % ncols_dst;
                if (row0 + r < nrows_x) {
                    const float total = smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c];
                    const int64_t dst_off =
                        sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + c * stride_col_dst + (row0 + r);
                    td_store_dst_scalar(dst, type_dst, dst_off, total);
                }
            }

            __syncthreads();
        }
    }
}

// Routed MoE MUL_MAT_ID kernel: grid = (row_blocks, n_expert_used, n_tokens), block = (32, 4).
// Handles negative expert IDs (skipped slots -> 0) and zero stream synchronization (CUDA Graph safe).
template <ggml_type type, int nrows_per_block>
static __global__ void mul_mat_vec_td_id(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        void * __restrict__ dst,
        const ggml_type type_src1,
        const ggml_type type_dst,
        const int64_t nb,
        const int64_t nrows_x,
        const int64_t stride_row_x,
        const int64_t stride_col_y,
        const int64_t stride_col_dst,
        const int64_t nchannels_y,
        const int64_t nchannels_dst,
        const int64_t stride_channel_x,
        const int64_t stride_channel_y,
        const int64_t stride_channel_dst,
        const int64_t ncols_dst,
        const int64_t ids_stride) {
    using block_t = typename td_block_traits<type>::block_t;
    constexpr int NWARPS = 4;

    const int lane    = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..3
    const int64_t row0 = (int64_t) blockIdx.x * nrows_per_block;

    __shared__ float smem[NWARPS][nrows_per_block];

    for (int64_t token_idx = blockIdx.z; token_idx < ncols_dst; token_idx += gridDim.z) {
        for (int64_t channel_dst = blockIdx.y; channel_dst < nchannels_dst; channel_dst += gridDim.y) {
            const int32_t id = ids[channel_dst + token_idx * ids_stride];
            const int64_t dst_base = channel_dst * stride_channel_dst + token_idx * stride_col_dst;

            if (id < 0) {
                if (warp_id == 0 && lane < nrows_per_block && row0 + lane < nrows_x) {
                    td_store_dst_scalar(dst, type_dst, dst_base + (row0 + lane), 0.0f);
                }
                __syncthreads();
                continue;
            }

            const int64_t channel_x = id;
            const int64_t channel_y = channel_dst % nchannels_y;

            const block_t * x_base = ((const block_t *) vx) + channel_x * stride_channel_x;
            const int64_t   y_base = channel_y * stride_channel_y + token_idx * stride_col_y;

            float acc[nrows_per_block];
#pragma unroll
            for (int r = 0; r < nrows_per_block; ++r) {
                acc[r] = 0.0f;
            }

            for (int64_t ib = warp_id; ib < nb; ib += NWARPS) {
                float d0[nrows_per_block];
                float d1[nrows_per_block];
#pragma unroll
                for (int r = 0; r < nrows_per_block; ++r) {
                    if (row0 + r < nrows_x) {
                        const block_t & xb = x_base[(row0 + r) * stride_row_x + ib];
                        d0[r] = __half2float(xb.d[0]);
                        d1[r] = __half2float(xb.d[1]);
                    } else {
                        d0[r] = 0.0f;
                        d1[r] = 0.0f;
                    }
                }

#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float x0, x1;
                    const int64_t k_off = ib * QK_TD + s * 64 + 2 * lane;
                    td_load_src1_pair(vy, type_src1, y_base + k_off, x0, x1);
                    td_rht64_forward_warp(x0, x1, lane);

#pragma unroll
                    for (int r = 0; r < nrows_per_block; ++r) {
                        if (row0 + r < nrows_x) {
                            const block_t & xb = x_base[(row0 + r) * stride_row_x + ib];
                            int w0, w1;
                            td_unpack_pair_block<type>(xb, s, lane, w0, w1);
                            const float d = (s < 2) ? d0[r] : d1[r];
                            acc[r] = fmaf(d * (float) w0, x0, fmaf(d * (float) w1, x1, acc[r]));
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < nrows_per_block; ++r) {
                const float sum = warp_reduce_sum<WARP_SIZE>(acc[r]);
                if (lane == 0) {
                    smem[warp_id][r] = sum;
                }
            }

            __syncthreads();

            if (warp_id == 0 && lane < nrows_per_block && row0 + lane < nrows_x) {
                const float total = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
                td_store_dst_scalar(dst, type_dst, dst_base + (row0 + lane), total);
            }

            __syncthreads();
        }
    }
}

template <ggml_type type, int ncols_dst>
static void launch_mul_mat_vec_td_dense(
        const void * vx, const void * vy, void * dst,
        const ggml_type type_src1, const ggml_type type_dst,
        const int64_t nb, const int64_t nrows_x,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_dst, const int64_t channel_ratio,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_dst, const int64_t sample_ratio,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        cudaStream_t stream) {
    constexpr int nrows_per_block = ncols_dst <= 4 ? 4 : 2;
    const dim3 block_dims(WARP_SIZE, 4, 1);
    const dim3 grid_dims(
        (int) ((nrows_x + nrows_per_block - 1) / nrows_per_block),
        (int) std::min<int64_t>(nchannels_dst, 65535),
        (int) std::min<int64_t>(nsamples_dst,  65535));
    mul_mat_vec_td<type, ncols_dst, nrows_per_block><<<grid_dims, block_dims, 0, stream>>>(
        vx, vy, dst, type_src1, type_dst, nb, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
}

template <ggml_type type>
static void launch_mul_mat_vec_td_switch_ncols(
        const void * vx, const void * vy, const int32_t * ids, void * dst,
        const ggml_type type_src1, const ggml_type type_dst,
        const int64_t nb, const int64_t nrows_x, const int64_t ncols_dst,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_y, const int64_t nchannels_dst, const int64_t channel_ratio,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_dst, const int64_t sample_ratio,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {
    if (ids != nullptr) {
        constexpr int nrows_per_block = 4;
        const dim3 block_dims(WARP_SIZE, 4, 1);
        const dim3 grid_dims(
            (int) ((nrows_x + nrows_per_block - 1) / nrows_per_block),
            (int) std::min<int64_t>(nchannels_dst, 65535),
            (int) std::min<int64_t>(ncols_dst,     65535));
        mul_mat_vec_td_id<type, nrows_per_block><<<grid_dims, block_dims, 0, stream>>>(
            vx, vy, ids, dst, type_src1, type_dst, nb, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_td_dense<type, 1>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 2:
            launch_mul_mat_vec_td_dense<type, 2>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 3:
            launch_mul_mat_vec_td_dense<type, 3>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 4:
            launch_mul_mat_vec_td_dense<type, 4>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 5:
            launch_mul_mat_vec_td_dense<type, 5>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 6:
            launch_mul_mat_vec_td_dense<type, 6>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 7:
            launch_mul_mat_vec_td_dense<type, 7>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 8:
            launch_mul_mat_vec_td_dense<type, 8>(
                vx, vy, dst, type_src1, type_dst, nb, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        default:
            GGML_ABORT("mul_mat_vec_td: unsupported ncols_dst = %lld", (long long) ncols_dst);
    }
}

void ggml_cuda_mul_mat_vec_td(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type == GGML_TYPE_I32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne00 % QK_TD == 0);
    GGML_ASSERT(nb00 == ts_src0);
    GGML_ASSERT(nb10 == ts_src1);
    GGML_ASSERT(nb0  == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const int64_t nb = ne00 / QK_TD;

    const int64_t s01 = nb01 / ts_src0;
    const int64_t s02 = nb02 / ts_src0;
    const int64_t s03 = nb03 / ts_src0;

    const int64_t s11 = nb11 / ts_src1;
    const int64_t s12 = nb12 / ts_src1;
    const int64_t s13 = nb13 / ts_src1;

    const int64_t s1 = nb1 / ts_dst;
    const int64_t s2 = nb2 / ts_dst;
    const int64_t s3 = nb3 / ts_dst;

    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t channel_ratio      = ids ? 1    : ne12 / ne02;
    const int64_t sample_ratio       = ids ? 1    : ne13 / ne03;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;
    const int64_t ids_stride         = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    const int32_t * ids_d = ids ? (const int32_t *) ids->data : nullptr;
    cudaStream_t stream   = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_TD_H1:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_H1>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_F24:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_F24>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_F600:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_F600>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_C2G_O15:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_C2G_O15>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_C3G_O15:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_C3G_O15>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_H2:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_H2>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_H3:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_H3>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_H4:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_H4>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        case GGML_TYPE_TD_H5:
            launch_mul_mat_vec_td_switch_ncols<GGML_TYPE_TD_H5>(
                src0->data, src1->data, ids_d, dst->data, src1->type, dst->type,
                nb, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, channel_ratio, s02, stride_channel_y, stride_channel_dst,
                ne3, sample_ratio, s03, s13, s3, ids_stride, stream);
            break;
        default:
            GGML_ABORT("ggml_cuda_mul_mat_vec_td: unsupported type %s", ggml_type_name(src0->type));
    }
}

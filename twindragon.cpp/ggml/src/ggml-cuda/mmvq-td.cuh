#pragma once

#include "common-context.cuh"

#define MMVQ_TD_MAX_BATCH_SIZE 8

static constexpr __host__ __device__ bool ggml_cuda_is_twindragon(const ggml_type type) {
    return type == GGML_TYPE_TD_H1   ||
           type == GGML_TYPE_TD_F24  ||
           type == GGML_TYPE_TD_F600 ||
           type == GGML_TYPE_TD_C2G_O15 ||
           type == GGML_TYPE_TD_C3G_O15 ||
           type == GGML_TYPE_TD_H2   ||
           type == GGML_TYPE_TD_H3   ||
           type == GGML_TYPE_TD_H4   ||
           type == GGML_TYPE_TD_H5;
}

void ggml_cuda_mul_mat_vec_td(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);

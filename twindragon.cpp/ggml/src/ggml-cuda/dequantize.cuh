#pragma once

#include "common.cuh"
#include "common-float.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d (branchless)
    const int bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const int bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = (2*bit_0 - 1) * d;
    v.y = (2*bit_1 - 1) * d;
}

static __device__ __forceinline__ void dequantize_q2_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q2_0 * x = (const block_q2_0 *) vx;

    const float d = x[ib].d;

    // Q2_0: 2 bits per element, 4 elements per byte.
    // Stored code c in {0,1,2,3} maps to symbol s = c - 1 in {-1, 0, +1, +2}.
    const int byte_index_0 = iqs / 4;
    const int bit_offset_0 = (iqs % 4) * 2;

    const int byte_index_1 = (iqs + 1) / 4;
    const int bit_offset_1 = ((iqs + 1) % 4) * 2;

    const int c0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 0x3;
    const int c1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 0x3;

    v.x = (c0 - 1) * d;
    v.y = (c1 - 1) * d;
}

static __device__ __forceinline__ int tq1_0_symbol(const block_tq1_0 * x, const int e) {
    constexpr int pow3[5] = {1, 3, 9, 27, 81};
    int b;
    int n;

    if (e < 160) {
        b = x->qs[e % 32];
        n = e / 32;
    } else if (e < 240) {
        b = x->qs[32 + (e - 160) % 16];
        n = (e - 160) / 16;
    } else {
        b = x->qh[(e - 240) % 4];
        n = (e - 240) / 4;
    }

    const int y = (b * pow3[n]) & 0xFF;
    return ((y * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_tq1_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_tq1_0 * x = (const block_tq1_0 *) vx;

    const float d = x[ib].d;

    v.x = tq1_0_symbol(x + ib, iqs + 0) * d;
    v.y = tq1_0_symbol(x + ib, iqs + 1) * d;
}

static __device__ __forceinline__ void dequantize_tq2_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_tq2_0 * x = (const block_tq2_0 *) vx;

    const float d = x[ib].d;
    const int shift = 2 * ((iqs >> 5) & 3);
    const int base  = 32 * (iqs >> 7) + (iqs & 31);

    v.x = (((x[ib].qs[base + 0] >> shift) & 3) - 1) * d;
    v.y = (((x[ib].qs[base + 1] >> shift) & 3) - 1) * d;
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}

//================================== k-quants

// Each call dequantizes one super-block of QK_K values into y using the
// thread layout of the caller: 32 threads for q4_K, 64 threads otherwise.

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q2_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q2_K * x = (const block_q2_K *) vx;

    const int64_t n   = tid/32;
    const int64_t l   = tid - 32*n;
    const int64_t is  = 8*n + l/16;

    const uint8_t q = x[ib].qs[32*n + l];
    dst_t * y = yy + 128*n;

    float dall = __low2half(x[ib].dm);
    float dmin = __high2half(x[ib].dm);
    y[l+ 0] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+0] & 0xF) * ((q >> 0) & 3) - dmin * (x[ib].scales[is+0] >> 4));
    y[l+32] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+2] & 0xF) * ((q >> 2) & 3) - dmin * (x[ib].scales[is+2] >> 4));
    y[l+64] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+4] & 0xF) * ((q >> 4) & 3) - dmin * (x[ib].scales[is+4] >> 4));
    y[l+96] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+6] & 0xF) * ((q >> 6) & 3) - dmin * (x[ib].scales[is+6] >> 4));
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q3_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q3_K * x = (const block_q3_K *) vx;

    const int64_t r = tid/4;
    const int64_t t = r/2;
    const int64_t is0 = r%2;
    const int64_t l0 = 16*is0 + 4*(tid%4);
    const int64_t n = t / 4;
    const int64_t j = t - 4*n;

    uint8_t m = 1 << (4*n + j);
    int64_t is = 8*n + 2*j + is0;
    int shift = 2*j;

    int8_t us = is <  4 ? (x[ib].scales[is-0] & 0xF) | (((x[ib].scales[is+8] >> 0) & 3) << 4) :
                is <  8 ? (x[ib].scales[is-0] & 0xF) | (((x[ib].scales[is+4] >> 2) & 3) << 4) :
                is < 12 ? (x[ib].scales[is-8] >>  4) | (((x[ib].scales[is+0] >> 4) & 3) << 4) :
                          (x[ib].scales[is-8] >>  4) | (((x[ib].scales[is-4] >> 6) & 3) << 4);
    float d_all = x[ib].d;
    float dl = d_all * (us - 32);

    dst_t * y = yy + 128*n + 32*j;
    const uint8_t * q = x[ib].qs + 32*n;
    const uint8_t * hm = x[ib].hmask;

    for (int l = l0; l < l0+4; ++l) {
        y[l] = ggml_cuda_cast<dst_t>(dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}

static inline __device__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q4_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q4_K * x = (const block_q4_K *) vx;

    // assume 32 threads
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t is  = 2*il;
    const int64_t n   = 4;

    dst_t * y = yy + 64*il + n*ir;

    const float dall = __low2half(x[ib].dm);
    const float dmin = __high2half(x[ib].dm);

    const uint8_t * q = x[ib].qs + 32*il + n*ir;

    uint8_t sc, m;
    get_scale_min_k4(is + 0, x[ib].scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    get_scale_min_k4(is + 1, x[ib].scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;
    for (int l = 0; l < n; ++l) {
        y[l + 0] = ggml_cuda_cast<dst_t>(d1 * (q[l] & 0xF) - m1);
        y[l +32] = ggml_cuda_cast<dst_t>(d2 * (q[l] >>  4) - m2);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q5_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q5_K * x = (const block_q5_K *) vx;

    // assume 64 threads - this is very slightly better than the one below
    const int64_t il  = tid/16;   // il is in 0...3
    const int64_t ir  = tid%16;   // ir is in 0...15
    const int64_t is  = 2*il;     // is is in 0...6

    dst_t * y = yy + 64*il + 2*ir;

    const float dall = __low2half(x[ib].dm);
    const float dmin = __high2half(x[ib].dm);

    const uint8_t * ql = x[ib].qs + 32*il + 2*ir;
    const uint8_t * qh = x[ib].qh + 2*ir;

    uint8_t sc, m;
    get_scale_min_k4(is + 0, x[ib].scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    get_scale_min_k4(is + 1, x[ib].scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;

    uint8_t   hm  = 1 << (2*il);
    y[ 0] = ggml_cuda_cast<dst_t>(d1 * ((ql[ 0] & 0xF) + (qh[ 0] & hm ? 16 : 0)) - m1);
    y[ 1] = ggml_cuda_cast<dst_t>(d1 * ((ql[ 1] & 0xF) + (qh[ 1] & hm ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = ggml_cuda_cast<dst_t>(d2 * ((ql[ 0] >>  4) + (qh[ 0] & hm ? 16 : 0)) - m2);
    y[33] = ggml_cuda_cast<dst_t>(d2 * ((ql[ 1] >>  4) + (qh[ 1] & hm ? 16 : 0)) - m2);
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q6_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q6_K * x = (const block_q6_K *) vx;

    // assume 64 threads - this is very slightly better than the one below
    const int64_t ip  = tid/32;   // ip is 0 or 1
    const int64_t il  = tid - 32*ip; // 0...32
    const int64_t is  = 8*ip + il/16;

    dst_t * y = yy + 128*ip + il;

    const float d = x[ib].d;

    const uint8_t * ql = x[ib].ql + 64*ip + il;
    const uint8_t   qh = x[ib].qh[32*ip + il];
    const int8_t  * sc = x[ib].scales + is;

    y[ 0] = ggml_cuda_cast<dst_t>(d * sc[0] * ((int8_t)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    y[32] = ggml_cuda_cast<dst_t>(d * sc[2] * ((int8_t)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    y[64] = ggml_cuda_cast<dst_t>(d * sc[4] * ((int8_t)((ql[ 0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
    y[96] = ggml_cuda_cast<dst_t>(d * sc[6] * ((int8_t)((ql[32]  >> 4) | (((qh >> 6) & 3) << 4)) - 32));
}

//================================== i-quants

// Each call dequantizes one super-block of QK_K values into y with 32
// threads; iq4_nl packs QK_K/QK4_NL sub-blocks per super-block.

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xxs * x = (const block_iq2_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * aux8 = (const uint8_t *)q2;
    const uint8_t  * grid = (const uint8_t *)(iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xs * x = (const block_iq2_xs *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * grid = (const uint8_t *)(iq2xs_grid + (q2[il] & 511));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_s * x = (const block_iq2_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * grid = (const uint8_t *)(iq2s_grid + (x[ibs].qs[4*ib+il] | ((x[ibs].qh[ib] << (8-2*il)) & 0x300)));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K/8+4*ib+il];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_xxs * x = (const block_iq3_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t  * q3 = x[ibs].qs + 8*ib;
    const uint16_t * gas = (const uint16_t *)(x[ibs].qs + QK_K/4) + 2*ib;
    const uint8_t  * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*il+0]);
    const uint8_t  * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*il+1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_s * x = (const block_iq3_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * qs = x[ibs].qs + 8*ib;
    const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*il+0] | ((x[ibs].qh[ib] << (8-2*il)) & 256)));
    const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*il+1] | ((x[ibs].qh[ib] << (7-2*il)) & 256)));
    const float d = (float)x[ibs].d * (1 + 2*((x[ibs].scales[ib/2] >> 4*(ib%2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4*ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq1_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq1_s * x = (const block_iq1_s  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float)x[ibs].d * (2*((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2]; const int8_t * q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4*ib+il] | (((x[ibs].qh[ib] >> 3*il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * (q[j] + delta));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq1_m(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq1_m * x = (const block_iq1_m  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * sc = (const uint16_t *)x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2*ib + il/2; // sc[ib16/4] >> 3*(ib16%4) -> sc[ib/2] >> 3*((2*ib+il/2)%4);
    const float d = (float)scale.f16 * (2*((sc[ib16/4] >> 3*(ib16%4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2*ib+il/2] & (0x08 << 4*(il%2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2]; const int8_t * q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4*ib+il] | (((x[ibs].qh[2*ib+il/2] >> 4*(il%2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * (q[j] + delta));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_nl(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq4_nl * x = (const block_iq4_nl *) vx + ibs*(QK_K/QK4_NL);

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ib].qs + 4*il;
    const float d = (float)x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq4_xs * x = (const block_iq4_xs *)vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ibs].qs + 16*ib + 4*il;
    const float d = (float)x[ibs].d * ((((x[ibs].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[ibs].scales_h >> 2*ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_mxfp4(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_mxfp4 * x = (const block_mxfp4 *) vx + ibs*(QK_K/QK_MXFP4);

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ib].qs + 4*il;
    const float d = ggml_cuda_e8m0_to_fp32(x[ib].e);
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q4[j] & 0xf]*0.5f);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q4[j] >>  4]*0.5f);
    }
}

//================================== Twindragon rate-ladder quants (H1..H5, F24, F600)

// 6-stage 64-point Walsh-Hadamard transform across a 32-thread warp.
// Lane `lane` (0..31) holds indices (2*lane, 2*lane + 1).
static __device__ __forceinline__ void td_fwht64_warp(float & v0, float & v1, const int lane) {
    // Stage 0 (h = 1): local butterfly within the pair (2*lane, 2*lane + 1)
    {
        const float a = v0;
        const float b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    // Stages 1..5 (h = 2, 4, 8, 16, 32): warp XOR butterflies across 32 lanes
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float p0 = ggml_cuda_shfl_xor(v0, mask, 32);
        const float p1 = ggml_cuda_shfl_xor(v1, mask, 32);
        const float s  = (lane & mask) ? -1.0f : 1.0f;
        v0 = p0 + s * v0;
        v1 = p1 + s * v1;
    }
}

// Forward orthonormal RHT-64: (1/8) * H_64 * D
static __device__ __forceinline__ void td_rht64_forward_warp(float & v0, float & v1, const int lane) {
    const int i0 = 2 * lane;
    if ((TD_RHT64_SIGN_MASK >> i0) & 1ULL) {
        v0 = -v0;
    }
    if ((TD_RHT64_SIGN_MASK >> (i0 + 1)) & 1ULL) {
        v1 = -v1;
    }
    td_fwht64_warp(v0, v1, lane);
    v0 *= 0.125f;
    v1 *= 0.125f;
}

// Inverse orthonormal RHT-64: (1/8) * D * H_64
static __device__ __forceinline__ void td_rht64_inverse_warp(float & v0, float & v1, const int lane) {
    const int i0 = 2 * lane;
    td_fwht64_warp(v0, v1, lane);
    v0 *= ((TD_RHT64_SIGN_MASK >> i0) & 1ULL) ? -0.125f : 0.125f;
    v1 *= ((TD_RHT64_SIGN_MASK >> (i0 + 1)) & 1ULL) ? -0.125f : 0.125f;
}

// Unpack the rotated integer pair (w0, w1) at sub-block `s` (0..3), pair `(2*lane, 2*lane + 1)`
// for Hurwitz-Twist types H1..H5 (`k_bits` in 1..5).
template <int k_bits>
static __device__ __forceinline__ void td_htwist_unpack_pair(
        const uint8_t * qs, const uint8_t tw[8], const int s, const int lane, int & w0, int & w1) {
    const int grp   = s >> 1;                // 0..1 (128-weight scale group)
    const int sub_p = ((s & 1) << 2) | (lane >> 3); // 0..7 (16-weight stripe within group-128)
    const int i     = (lane & 7) << 1;       // 0, 2, ..., 14 (pair offset in 16-weight stripe)

    uint32_t u0 = 0;
    uint32_t u1 = 0;
    if constexpr (k_bits == 1) {
        const int off = grp * 16 + i;
        u0 = (qs[off + 0] >> sub_p) & 1u;
        u1 = (qs[off + 1] >> sub_p) & 1u;
    } else if constexpr (k_bits == 2) {
        const int off = s * 16 + i;
        const int sh  = (lane >> 3) * 2;
        u0 = (qs[off + 0] >> sh) & 3u;
        u1 = (qs[off + 1] >> sh) & 3u;
    } else if constexpr (k_bits == 3) {
        const int off_lo = s * 16 + i;
        const int sh_lo  = (lane >> 3) * 2;
        const int off_hi = 64 + grp * 16 + i;
        u0 = ((qs[off_lo + 0] >> sh_lo) & 3u) | (((qs[off_hi + 0] >> sub_p) & 1u) << 2);
        u1 = ((qs[off_lo + 1] >> sh_lo) & 3u) | (((qs[off_hi + 1] >> sub_p) & 1u) << 2);
    } else if constexpr (k_bits == 4) {
        const int g   = (s << 1) | (lane >> 4);
        const int off = g * 16 + i;
        const int sh  = ((lane >> 3) & 1) * 4;
        u0 = (qs[off + 0] >> sh) & 0x0Fu;
        u1 = (qs[off + 1] >> sh) & 0x0Fu;
    } else if constexpr (k_bits == 5) {
        const int g      = (s << 1) | (lane >> 4);
        const int off_lo = g * 16 + i;
        const int sh_lo  = ((lane >> 3) & 1) * 4;
        const int off_hi = 128 + grp * 16 + i;
        u0 = ((qs[off_lo + 0] >> sh_lo) & 0x0Fu) | (((qs[off_hi + 0] >> sub_p) & 1u) << 4);
        u1 = ((qs[off_lo + 1] >> sh_lo) & 0x0Fu) | (((qs[off_hi + 1] >> sub_p) & 1u) << 4);
    }

    constexpr int max_odd = (1 << k_bits) - 1;
    const int a = 2 * (int) u0 - max_odd;
    const int b = 2 * (int) u1 - max_odd;
    const bool twisted = ((tw[(s << 1) | (lane >> 4)] >> ((lane >> 1) & 7)) & 1u) != 0;
    w0 = twisted ? (-a + b) : a;
    w1 = twisted ? (-a - b) : b;
}

static __device__ __forceinline__ void td_f24_unpack_pair(
        const uint8_t qs[48], const int s, const int lane, int & w0, int & w1) {
    const int g = (s << 2) | (lane >> 3);
    const int r = (lane >> 1) & 3;
    const uint8_t * qp = qs + 3 * g;
    const uint32_t p   = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16);
    const uint32_t idx = (p >> (6 * r)) & 63u;
    const uint32_t w   = td_f24_lut[idx] >> ((lane & 1) * 16);
    w0 = (int) (int8_t) ( w       & 0xFFu);
    w1 = (int) (int8_t) ((w >> 8) & 0xFFu);
}

static __device__ __forceinline__ void td_f600_unpack_pair(
        const uint8_t qs[64], const int s, const int lane, int & w0, int & w1) {
    const int c = s * 16 + (lane >> 1);
    const uint32_t w = td_f600_lut[qs[c]] >> ((lane & 1) * 16);
    w0 = (int) (int8_t) ( w       & 0xFFu);
    w1 = (int) (int8_t) ((w >> 8) & 0xFFu);
}

// Oct1.5: decodes 4-weight chunk c (0..63) of a block to packed int8x4
static __device__ __forceinline__ uint32_t td_oct15_add_i8x4(uint32_t a, uint32_t b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

static __device__ __forceinline__ uint32_t td_c2g_o15_chunk(const uint8_t * qs, const int c) {
    const int bit = 20 * (c >> 1);
    const int o   = bit >> 3;
    const uint32_t p = ((uint32_t) qs[o] | ((uint32_t) qs[o + 1] << 8) | ((uint32_t) qs[o + 2] << 16)) >> (bit & 7);
    const uint32_t h = (p >> (7 * (c & 1))) & 0x7Fu;
    const uint32_t t = ((p >> 14) & 3u) | (((p >> (16 + 2 * (c & 1))) & 3u) << 2);
    return td_oct15_add_i8x4(td_oct15_head_t2_lut[h], td_oct15_tail_t2_lut[(((h * 171u) >> 12) << 4) | t]);
}

static __device__ __forceinline__ uint32_t td_c3g_o15_chunk(const uint8_t * qs, const int c) {
    const int o = 3 * (c >> 1);
    const uint32_t p = (uint32_t) qs[o] | ((uint32_t) qs[o + 1] << 8) | ((uint32_t) qs[o + 2] << 16);
    const uint32_t h = (p >> (7 * (c & 1))) & 0x7Fu;
    const uint32_t t = ((p >> 14) & 3u) | (((p >> (16 + 4 * (c & 1))) & 15u) << 2);
    return td_oct15_add_i8x4(td_oct15_head_t3_lut[h], td_oct15_tail_t3_lut[(((h * 171u) >> 12) << 6) | t]);
}

static __device__ __forceinline__ void td_c2g_o15_unpack_pair(
        const uint8_t * qs, const int s, const int lane, int & w0, int & w1) {
    const int c = s * 16 + (lane >> 1);
    const uint32_t w = td_c2g_o15_chunk(qs, c) >> ((lane & 1) * 16);
    w0 = (int) (int8_t) ( w       & 0xFFu);
    w1 = (int) (int8_t) ((w >> 8) & 0xFFu);
}

static __device__ __forceinline__ void td_c3g_o15_unpack_pair(
        const uint8_t * qs, const int s, const int lane, int & w0, int & w1) {
    const int c = s * 16 + (lane >> 1);
    const uint32_t w = td_c3g_o15_chunk(qs, c) >> ((lane & 1) * 16);
    w0 = (int) (int8_t) ( w       & 0xFFu);
    w1 = (int) (int8_t) ((w >> 8) & 0xFFu);
}

// Each call dequantizes one QK_TD (256-weight) super-block into yy with 32 threads (1 warp),
// applying the exact inverse RHT-64 in registers.
template <typename block_t, int k_bits, typename dst_t>
static __device__ __forceinline__ void dequantize_td_htwist(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_t & xb = ((const block_t *) vx)[ib];
    const float d0 = __half2float(xb.d[0]);
    const float d1 = __half2float(xb.d[1]);
    const int lane = tid & 31;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int w0, w1;
        td_htwist_unpack_pair<k_bits>(xb.qs, xb.tw, s, lane, w0, w1);
        const float d = (s < 2) ? d0 : d1;
        float v0 = d * (float) w0;
        float v1 = d * (float) w1;
        td_rht64_inverse_warp(v0, v1, lane);
        yy[s * 64 + 2 * lane + 0] = ggml_cuda_cast<dst_t>(v0);
        yy[s * 64 + 2 * lane + 1] = ggml_cuda_cast<dst_t>(v1);
    }
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_h1(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    dequantize_td_htwist<block_td_h1, 1, dst_t>(vx, ib, yy, tid);
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_h2(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    dequantize_td_htwist<block_td_h2, 2, dst_t>(vx, ib, yy, tid);
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_h3(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    dequantize_td_htwist<block_td_h3, 3, dst_t>(vx, ib, yy, tid);
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_h4(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    dequantize_td_htwist<block_td_h4, 4, dst_t>(vx, ib, yy, tid);
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_h5(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    dequantize_td_htwist<block_td_h5, 5, dst_t>(vx, ib, yy, tid);
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_f24(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_td_f24 & xb = ((const block_td_f24 *) vx)[ib];
    const float d0 = __half2float(xb.d[0]);
    const float d1 = __half2float(xb.d[1]);
    const int lane = tid & 31;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int w0, w1;
        td_f24_unpack_pair(xb.qs, s, lane, w0, w1);
        const float d = (s < 2) ? d0 : d1;
        float v0 = d * (float) w0;
        float v1 = d * (float) w1;
        td_rht64_inverse_warp(v0, v1, lane);
        yy[s * 64 + 2 * lane + 0] = ggml_cuda_cast<dst_t>(v0);
        yy[s * 64 + 2 * lane + 1] = ggml_cuda_cast<dst_t>(v1);
    }
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_f600(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_td_f600 & xb = ((const block_td_f600 *) vx)[ib];
    const float d0 = __half2float(xb.d[0]);
    const float d1 = __half2float(xb.d[1]);
    const int lane = tid & 31;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int w0, w1;
        td_f600_unpack_pair(xb.qs, s, lane, w0, w1);
        const float d = (s < 2) ? d0 : d1;
        float v0 = d * (float) w0;
        float v1 = d * (float) w1;
        td_rht64_inverse_warp(v0, v1, lane);
        yy[s * 64 + 2 * lane + 0] = ggml_cuda_cast<dst_t>(v0);
        yy[s * 64 + 2 * lane + 1] = ggml_cuda_cast<dst_t>(v1);
    }
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_c2g_o15(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_td_c2g_o15 & xb = ((const block_td_c2g_o15 *) vx)[ib];
    const float d0 = __half2float(xb.d[0]);
    const float d1 = __half2float(xb.d[1]);
    const int lane = tid & 31;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int w0, w1;
        td_c2g_o15_unpack_pair(xb.qs, s, lane, w0, w1);
        const float d = (s < 2) ? d0 : d1;
        float v0 = d * (float) w0;
        float v1 = d * (float) w1;
        td_rht64_inverse_warp(v0, v1, lane);
        yy[s * 64 + 2 * lane + 0] = ggml_cuda_cast<dst_t>(v0);
        yy[s * 64 + 2 * lane + 1] = ggml_cuda_cast<dst_t>(v1);
    }
}

template <typename dst_t>
static __device__ __forceinline__ void dequantize_td_c3g_o15(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_td_c3g_o15 & xb = ((const block_td_c3g_o15 *) vx)[ib];
    const float d0 = __half2float(xb.d[0]);
    const float d1 = __half2float(xb.d[1]);
    const int lane = tid & 31;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int w0, w1;
        td_c3g_o15_unpack_pair(xb.qs, s, lane, w0, w1);
        const float d = (s < 2) ? d0 : d1;
        float v0 = d * (float) w0;
        float v1 = d * (float) w1;
        td_rht64_inverse_warp(v0, v1, lane);
        yy[s * 64 + 2 * lane + 0] = ggml_cuda_cast<dst_t>(v0);
        yy[s * 64 + 2 * lane + 1] = ggml_cuda_cast<dst_t>(v1);
    }
}

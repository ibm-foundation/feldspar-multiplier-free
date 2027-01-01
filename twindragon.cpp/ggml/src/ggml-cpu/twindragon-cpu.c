// Twindragon CPU SIMD Kernels (x86 AVX-512 VNNI/VBMI/non-VNNI, AVX2, ARM NEON sdot, scalar fallback)
// Covers all Twindragon weight types (TD_H1..TD_H5, TD_F24, TD_F600, TD_C2G_O15, TD_C3G_O15)
// paired with the Q8_RHT64 rotated INT8 activation block (with pre-computed Hurwitz adjoint qt).

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "ggml-quants.h"
#include "quants.h"
#include "ggml-twindragon.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define TD_HAVE_AVX512 1
#if defined(__AVX512VNNI__)
#define TD_HAVE_AVX512_VNNI 1
#endif
#if defined(__AVX512VBMI__)
#define TD_HAVE_AVX512_VBMI 1
#endif
#endif

// Hardware FP16 -> FP32 conversion when available (avoids 256 KB LUT misses and ggml_cpu_init dependency).
static inline float td_fp16_to_fp32(ggml_fp16_t h) {
#if defined(__F16C__)
    return GGML_CPU_COMPUTE_FP16_TO_FP32(h);
#elif defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    return GGML_CPU_COMPUTE_FP16_TO_FP32(h);
#else
    return GGML_FP16_TO_FP32(h);
#endif
}

// ============================================================================
// CPU Quantizer Entrypoints
// ============================================================================

void quantize_row_td_h1  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_h1_ref  (x, (block_td_h1   *) y, k); }
void quantize_row_td_f24 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_f24_ref (x, (block_td_f24  *) y, k); }
void quantize_row_td_f600(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_f600_ref(x, (block_td_f600 *) y, k); }
void quantize_row_td_c2g_o15(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_c2g_o15_ref(x, (block_td_c2g_o15 *) y, k); }
void quantize_row_td_c3g_o15(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_c3g_o15_ref(x, (block_td_c3g_o15 *) y, k); }
void quantize_row_td_h2  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_h2_ref  (x, (block_td_h2   *) y, k); }
void quantize_row_td_h3  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_h3_ref  (x, (block_td_h3   *) y, k); }
void quantize_row_td_h4  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_h4_ref  (x, (block_td_h4   *) y, k); }
void quantize_row_td_h5  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { quantize_row_td_h5_ref  (x, (block_td_h5   *) y, k); }

#if defined(__ARM_NEON)
static inline void td_rht64_forward_neon(const float * GGML_RESTRICT src, float * GGML_RESTRICT dst) {
    const uint64_t smask = TD_RHT64_SIGN_MASK;
    float32x4_t v[16];
    for (int i = 0; i < 16; ++i) {
        const uint32_t m[4] = {
            ((smask >> (4*i + 0)) & 1ULL) ? 0x80000000u : 0u,
            ((smask >> (4*i + 1)) & 1ULL) ? 0x80000000u : 0u,
            ((smask >> (4*i + 2)) & 1ULL) ? 0x80000000u : 0u,
            ((smask >> (4*i + 3)) & 1ULL) ? 0x80000000u : 0u,
        };
        float32x4_t x = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(src + 4*i)), vld1q_u32(m)));
        const float32x4_t ev = vtrn1q_f32(x, x);
        const float32x4_t od = vtrn2q_f32(x, x);
        static const uint32_t flip_odd[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
        x = vaddq_f32(ev, vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(od), vld1q_u32(flip_odd))));
        const float32x2_t lo = vget_low_f32(x);
        const float32x2_t hi = vget_high_f32(x);
        v[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    for (int i = 0; i < 16; i += 2) {
        const float32x4_t a = v[i], b = v[i + 1];
        v[i]     = vaddq_f32(a, b);
        v[i + 1] = vsubq_f32(a, b);
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const float32x4_t a = v[i + j], b = v[i + j + 2];
            v[i + j]     = vaddq_f32(a, b);
            v[i + j + 2] = vsubq_f32(a, b);
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float32x4_t a = v[i + j], b = v[i + j + 4];
            v[i + j]     = vaddq_f32(a, b);
            v[i + j + 4] = vsubq_f32(a, b);
        }
    }
    const float32x4_t vinv8 = vdupq_n_f32(0.125f);
    for (int j = 0; j < 8; ++j) {
        const float32x4_t a = v[j], b = v[j + 8];
        vst1q_f32(dst + 4*j,      vmulq_f32(vaddq_f32(a, b), vinv8));
        vst1q_f32(dst + 4*(j+8),  vmulq_f32(vsubq_f32(a, b), vinv8));
    }
}
#endif

void quantize_row_q8_rht64(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    block_q8_rht64 * GGML_RESTRICT y = (block_q8_rht64 *) vy;
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    const uint64_t smask = TD_RHT64_SIGN_MASK;
    const int qmax = (int) ggml_td_get_activation_qmax();
    const float inv_qmax = 1.0f / (float) qmax;

    for (int64_t ib = 0; ib < nb; ++ib) {
        float xr[QK_TD];
        float xt[QK_TD];
        for (int s = 0; s < 4; ++s) {
            const float * src = x + ib*QK_TD + s*64;
            float * dst = xr + s*64;
#if defined(__ARM_NEON)
            td_rht64_forward_neon(src, dst);
#else
            for (int j = 0; j < 64; ++j) {
                dst[j] = ((smask >> j) & 1ULL) ? -src[j] : src[j];
            }
            for (int h = 1; h < 64; h <<= 1) {
                const int step = h << 1;
                for (int i = 0; i < 64; i += step) {
                    for (int j = 0; j < h; ++j) {
                        const float a = dst[i + j];
                        const float b = dst[i + j + h];
                        dst[i + j]     = a + b;
                        dst[i + j + h] = a - b;
                    }
                }
            }
            for (int j = 0; j < 64; ++j) {
                dst[j] *= 0.125f;
            }
#endif
        }
        (void) smask;

        for (int grp = 0; grp < 2; ++grp) {
            const float * xg = xr + grp*128;
            float       * tg = xt + grp*128;
            int8_t * dst_q = y[ib].qs + grp*128;
            int8_t * dst_t = y[ib].qt + grp*128;
#if defined(__ARM_NEON)
            static const uint32_t flip_ev_arr[4] = { 0x80000000u, 0u, 0x80000000u, 0u };
            const uint32x4_t flip_ev = vld1q_u32(flip_ev_arr);
            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < 128; j += 4) {
                const float32x4_t v = vld1q_f32(xg + j);
                const float32x4_t ev = vtrn1q_f32(v, v);
                const float32x4_t od = vtrn2q_f32(v, v);
                const float32x4_t t  = vsubq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(ev), flip_ev)), od);
                vst1q_f32(tg + j, t);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(v));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(t));
            }
            const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            const float d = amax * inv_qmax;
            const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            y[ib].d[grp] = d;
            const float32x4_t vid = vdupq_n_f32(id);
            const int8x16_t vmin8 = vdupq_n_s8((int8_t) (-qmax));
            const int8x16_t vmax8 = vdupq_n_s8((int8_t)   qmax);
            for (int j = 0; j < 128; j += 16) {
                const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j +  0), vid));
                const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j +  4), vid));
                const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j +  8), vid));
                const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 12), vid));
                int8x16_t q8 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                           vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
                vst1q_s8(dst_q + j, vmaxq_s8(vmin8, vminq_s8(vmax8, q8)));

                const int32x4_t t0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tg + j +  0), vid));
                const int32x4_t t1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tg + j +  4), vid));
                const int32x4_t t2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tg + j +  8), vid));
                const int32x4_t t3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tg + j + 12), vid));
                int8x16_t t8 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(t0), vqmovn_s32(t1))),
                                           vqmovn_s16(vcombine_s16(vqmovn_s32(t2), vqmovn_s32(t3))));
                vst1q_s8(dst_t + j, vmaxq_s8(vmin8, vminq_s8(vmax8, t8)));
            }
#else
            float amax = 0.0f;
            for (int j = 0; j < 128; j += 2) {
                const float y0 = xg[j + 0];
                const float y1 = xg[j + 1];
                const float t0 = -y0 - y1;
                const float t1 =  y0 - y1;
                tg[j + 0] = t0;
                tg[j + 1] = t1;
                const float a0 = fabsf(y0), a1 = fabsf(y1);
                const float b0 = fabsf(t0), b1 = fabsf(t1);
                if (a0 > amax) amax = a0;
                if (a1 > amax) amax = a1;
                if (b0 > amax) amax = b0;
                if (b1 > amax) amax = b1;
            }
            const float d = amax * inv_qmax;
            const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            y[ib].d[grp] = d;
            for (int j = 0; j < 128; ++j) {
                int q = (int) lrintf(xg[j] * id);
                if (q < -qmax) q = -qmax;
                if (q >  qmax) q =  qmax;
                dst_q[j] = (int8_t) q;

                int qt = (int) lrintf(tg[j] * id);
                if (qt < -qmax) qt = -qmax;
                if (qt >  qmax) qt =  qmax;
                dst_t[j] = (int8_t) qt;
            }
#endif
        }
    }
}

// ============================================================================
// Architecture-Specific SIMD Helpers
// ============================================================================

#if defined(TD_HAVE_AVX512)

typedef struct { uint8_t b[2]; } td_tw16_mem;

static inline __mmask16 td_load_tw16(const uint8_t * tw2) {
#if defined(__GNUC__) || defined(__clang__)
    __mmask16 k;
    __asm__("kmovw %1, %0" : "=Yk"(k) : "m"(*(const td_tw16_mem *) tw2));
    return k;
#else
    return _load_mask16((__mmask16 *) (uintptr_t) tw2);
#endif
}

static inline int32_t td_hsum512_epi32(__m512i v) {
    return _mm512_reduce_add_epi32(v);
}

static inline void td_hsum2_512(__m512i a0, __m512i a1, int32_t * out0, int32_t * out1) {
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    const __m256i y  = _mm256_add_epi32(_mm512_castsi512_si256(t0), _mm512_extracti64x4_epi64(t0, 1));
    const __m128i x  = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    const __m128i s  = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
    *out0 = _mm_cvtsi128_si32(s);
    *out1 = _mm_extract_epi32(s, 1);
}

static inline __m128i td_hsum4_512(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
    const __m512i s  = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
    const __m256i y  = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
}

static inline float td_hsum128_ps(__m128 v) {
    const __m128 s1 = _mm_add_ps(v, _mm_movehl_ps(v, v));
    const __m128 s2 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s2);
}

static inline __m128 td_load4_f32_pair(const float a[2], const float b[2]) {
    uint64_t u0, u1;
    memcpy(&u0, a, 8);
    memcpy(&u1, b, 8);
    return _mm_castsi128_ps(_mm_set_epi64x((long long) u1, (long long) u0));
}

static inline __m128 td_cvt4_fp16_ps(const ggml_half d0[2], const ggml_half d1[2]) {
#if defined(__F16C__)
    uint32_t u0, u1;
    memcpy(&u0, d0, 4);
    memcpy(&u1, d1, 4);
    return _mm_cvtph_ps(_mm_set_epi32(0, 0, (int32_t) u1, (int32_t) u0));
#else
    return _mm_set_ps(td_fp16_to_fp32(d1[1]), td_fp16_to_fp32(d1[0]), td_fp16_to_fp32(d0[1]), td_fp16_to_fp32(d0[0]));
#endif
}

static inline __m512i td_avx512_zero(void) {
#if defined(__GNUC__) && !defined(__clang__)
    __m512i z;
    __asm__ volatile("vpxord %0, %0, %0" : "=v"(z));
    return z;
#else
    return _mm512_setzero_si512();
#endif
}

// Prevent GCC from folding the same 64-byte unaligned load into both vpandd and vpsrlw.
static inline __m512i td_avx512_loadu_once(const void * p) {
    __m512i v = _mm512_loadu_si512(p);
#if defined(__GNUC__) && !defined(__clang__)
    __asm__("" : "+v"(v));
#endif
    return v;
}

static inline __m512i td_avx512_mask_sub_inplace(__m512i a, __mmask64 k, __m512i lhs) {
#if defined(__GNUC__) && !defined(__clang__)
    __asm__("vpsubb %0, %2, %0%{%1%}" : "+v"(a) : "Yk"(k), "v"(lhs));
    return a;
#else
    return _mm512_mask_sub_epi8(a, k, lhs, a);
#endif
}

// Each twist bit selects 4 consecutive bytes (1 int32 lane), so 16 twist bits drive vpblendmd directly.
static inline __m512i td_avx512_load_twist(const int8_t * yq, const int8_t * yt, __mmask16 k_tw) {
    const __m512i vq = _mm512_loadu_si512((const void *) yq);
    return _mm512_mask_loadu_epi32(vq, k_tw, (const void *) yt);
}

// Sign-transfer dot: transfers weight sign (k_neg) onto signed activations y in [-127, +127].
// Since |y| <= 127, negation (0 - y) never overflows int8.
static inline __m512i td_avx512_dot128_signed_pair(
        __m512i aq0, __m512i aq1, __mmask64 kn0, __mmask64 kn1,
        __m512i x0, __m512i x1, __m512i zero, __m512i ones_16) {
    const __m512i sy0 = td_avx512_mask_sub_inplace(x0, kn0, zero);
    const __m512i sy1 = td_avx512_mask_sub_inplace(x1, kn1, zero);
#if defined(TD_HAVE_AVX512_VNNI)
    (void) ones_16;
    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), aq0, sy0), aq1, sy1);
#else
    // Max |pu0 + pu1| for |q| <= 31 and |y| <= 127: 2 * (31 * 127 * 2) = 15748 <= 32767.
    const __m512i pu = _mm512_add_epi16(_mm512_maddubs_epi16(aq0, sy0), _mm512_maddubs_epi16(aq1, sy1));
    return _mm512_madd_epi16(pu, ones_16);
#endif
}

static inline __m512i td_avx512_dot128_u8(
        __m512i w0, __m512i w1, const int8_t * yq, __m512i ones_16) {
    const __m512i x0 = _mm512_loadu_si512((const void *) (yq +  0));
    const __m512i x1 = _mm512_loadu_si512((const void *) (yq + 64));
#if defined(TD_HAVE_AVX512_VNNI)
    (void) ones_16;
    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), w0, x0), w1, x1);
#else
    const __m512i pu = _mm512_add_epi16(_mm512_maddubs_epi16(w0, x0), _mm512_maddubs_epi16(w1, x1));
    return _mm512_madd_epi16(pu, ones_16);
#endif
}

static inline __m512i td_avx512_sum128_s8(const int8_t * yq, __m512i ones_u8, __m512i ones_16) {
    const __m512i x0 = _mm512_loadu_si512((const void *) (yq +  0));
    const __m512i x1 = _mm512_loadu_si512((const void *) (yq + 64));
#if defined(TD_HAVE_AVX512_VNNI)
    (void) ones_16;
    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), ones_u8, x0), ones_u8, x1);
#else
    const __m512i ps = _mm512_add_epi16(_mm512_maddubs_epi16(ones_u8, x0), _mm512_maddubs_epi16(ones_u8, x1));
    return _mm512_madd_epi16(ps, ones_16);
#endif
}

typedef struct {
    __m512i zero;
    __m512i ones_u8;
    __m512i ones_16;
    __m512i mask02;
    __m512i mask03;
    __m512i mask04;
    __m512i mask07;
    __m512i mask08;
    __m512i mask0f;
    __m512i mask10;
    __m512i mask1f;
    __m512i aq_lut_h2;
    __m512i aq_lut_h3;
    __m512i aq_lut_h4;
#if defined(TD_HAVE_AVX512_VBMI)
    __m512i vpermb_lut_h2;
    __m512i vpermb_lut_h3;
#endif
    __m512i perm_h4_lo;
    __m512i perm_h4_hi;
    __m512i shift_k2;
    __m512i qh_bit_lo;
    __m512i qh_bit_hi;
    __m512i qh_bit_even;
    __m512i qh_bit_odd;
} td_avx512_consts;

static inline td_avx512_consts td_make_avx512_consts(void) {
    td_avx512_consts c;
    c.zero       = _mm512_setzero_si512();
    c.ones_u8    = _mm512_set1_epi8(1);
    c.ones_16    = _mm512_set1_epi16(1);
    c.mask02     = _mm512_set1_epi8(0x02);
    c.mask03     = _mm512_set1_epi8(0x03);
    c.mask04     = _mm512_set1_epi8(0x04);
    c.mask07     = _mm512_set1_epi8(0x07);
    c.mask08     = _mm512_set1_epi8(0x08);
    c.mask0f     = _mm512_set1_epi8(0x0F);
    c.mask10     = _mm512_set1_epi8(0x10);
    c.mask1f     = _mm512_set1_epi8(0x1F);
    c.aq_lut_h2  = _mm512_broadcast_i32x4(_mm_setr_epi8(3, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    c.aq_lut_h3  = _mm512_broadcast_i32x4(_mm_setr_epi8(1, 3, 5, 7, 7, 5, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0));
    c.aq_lut_h4  = _mm512_broadcast_i32x4(_mm_setr_epi8(15, 13, 11, 9, 7, 5, 3, 1, 1, 3, 5, 7, 9, 11, 13, 15));
#if defined(TD_HAVE_AVX512_VBMI)
    c.vpermb_lut_h2 = _mm512_set1_epi32(0x03010103);
    c.vpermb_lut_h3 = _mm512_set1_epi32(0x07050301);
#endif
    c.perm_h4_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    c.perm_h4_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    c.shift_k2   = _mm512_set_epi64(
        (long long) 0x0006000600060006ULL, (long long) 0x0006000600060006ULL,
        (long long) 0x0004000400040004ULL, (long long) 0x0004000400040004ULL,
        (long long) 0x0002000200020002ULL, (long long) 0x0002000200020002ULL,
        0LL, 0LL);
    c.qh_bit_lo  = _mm512_set_epi64(
        (long long) 0x0808080808080808ULL, (long long) 0x0808080808080808ULL,
        (long long) 0x0404040404040404ULL, (long long) 0x0404040404040404ULL,
        (long long) 0x0202020202020202ULL, (long long) 0x0202020202020202ULL,
        (long long) 0x0101010101010101ULL, (long long) 0x0101010101010101ULL);
    c.qh_bit_hi  = _mm512_set_epi64(
        (long long) 0x8080808080808080ULL, (long long) 0x8080808080808080ULL,
        (long long) 0x4040404040404040ULL, (long long) 0x4040404040404040ULL,
        (long long) 0x2020202020202020ULL, (long long) 0x2020202020202020ULL,
        (long long) 0x1010101010101010ULL, (long long) 0x1010101010101010ULL);
    c.qh_bit_even = _mm512_set_epi64(
        (long long) 0x4040404040404040ULL, (long long) 0x4040404040404040ULL,
        (long long) 0x1010101010101010ULL, (long long) 0x1010101010101010ULL,
        (long long) 0x0404040404040404ULL, (long long) 0x0404040404040404ULL,
        (long long) 0x0101010101010101ULL, (long long) 0x0101010101010101ULL);
    c.qh_bit_odd  = _mm512_set_epi64(
        (long long) 0x8080808080808080ULL, (long long) 0x8080808080808080ULL,
        (long long) 0x2020202020202020ULL, (long long) 0x2020202020202020ULL,
        (long long) 0x0808080808080808ULL, (long long) 0x0808080808080808ULL,
        (long long) 0x0202020202020202ULL, (long long) 0x0202020202020202ULL);
    return c;
}

// Per-group (128 weights) H-Twist dot helpers.
static inline __m512i td_avx512_dot128_h1(const uint8_t * qs_grp, const uint8_t * tw_grp, const int8_t * yq, const int8_t * yt, const td_avx512_consts * c) {
    const __m512i qh  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) qs_grp));
    const __mmask64 kn0 = _mm512_testn_epi8_mask(qh, c->qh_bit_lo);
    const __mmask64 kn1 = _mm512_testn_epi8_mask(qh, c->qh_bit_hi);
    const __m512i x0  = td_avx512_load_twist(yq +  0, yt +  0, td_load_tw16(tw_grp + 0));
    const __m512i x1  = td_avx512_load_twist(yq + 64, yt + 64, td_load_tw16(tw_grp + 2));
    return td_avx512_dot128_signed_pair(c->ones_u8, c->ones_u8, kn0, kn1, x0, x1, c->zero, c->ones_16);
}

static inline __m512i td_avx512_dot128_h2(const uint8_t * qs_grp, const uint8_t * tw_grp, const int8_t * yq, const int8_t * yt, const td_avx512_consts * c) {
    const __m512i r0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs_grp +  0)));
    const __m512i r1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs_grp + 16)));
    const __m512i s0 = _mm512_srlv_epi16(r0, c->shift_k2);
    const __m512i s1 = _mm512_srlv_epi16(r1, c->shift_k2);
    const __m512i x0 = td_avx512_load_twist(yq +  0, yt +  0, td_load_tw16(tw_grp + 0));
    const __m512i x1 = td_avx512_load_twist(yq + 64, yt + 64, td_load_tw16(tw_grp + 2));
#if defined(TD_HAVE_AVX512_VBMI)
    const __mmask64 kn0 = _mm512_testn_epi8_mask(s0, c->mask02);
    const __mmask64 kn1 = _mm512_testn_epi8_mask(s1, c->mask02);
    const __m512i aq0 = _mm512_permutexvar_epi8(s0, c->vpermb_lut_h2);
    const __m512i aq1 = _mm512_permutexvar_epi8(s1, c->vpermb_lut_h2);
    return td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1, x0, x1, c->zero, c->ones_16);
#elif defined(TD_HAVE_AVX512_VNNI)
    const __m512i u0  = _mm512_and_si512(s0, c->mask03);
    const __m512i u1  = _mm512_and_si512(s1, c->mask03);
    const __m512i au  = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), u0, x0), u1, x1);
    const __m512i as3 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), c->mask03, x0), c->mask03, x1);
    return _mm512_sub_epi32(_mm512_add_epi32(au, au), as3);
#else
    const __m512i u0  = _mm512_and_si512(s0, c->mask03);
    const __m512i u1  = _mm512_and_si512(s1, c->mask03);
    const __mmask64 kn0 = _mm512_testn_epi8_mask(u0, c->mask02);
    const __mmask64 kn1 = _mm512_testn_epi8_mask(u1, c->mask02);
    const __m512i aq0 = _mm512_shuffle_epi8(c->aq_lut_h2, u0);
    const __m512i aq1 = _mm512_shuffle_epi8(c->aq_lut_h2, u1);
    return td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1, x0, x1, c->zero, c->ones_16);
#endif
}

static inline __m512i td_avx512_dot128_h3(const uint8_t * ql_grp, const uint8_t * qh_grp, const uint8_t * tw_grp, const int8_t * yq, const int8_t * yt, const td_avx512_consts * c) {
    const __m512i qh  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) qh_grp));
    const __m512i r0  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (ql_grp +  0)));
    const __m512i r1  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (ql_grp + 16)));
    const __m512i s0  = _mm512_srlv_epi16(r0, c->shift_k2);
    const __m512i s1  = _mm512_srlv_epi16(r1, c->shift_k2);
    const __mmask64 kn0 = _mm512_testn_epi8_mask(qh, c->qh_bit_lo);
    const __mmask64 kn1 = _mm512_testn_epi8_mask(qh, c->qh_bit_hi);
#if defined(TD_HAVE_AVX512_VBMI)
    const __m512i ap0 = _mm512_permutexvar_epi8(s0, c->vpermb_lut_h3);
    const __m512i ap1 = _mm512_permutexvar_epi8(s1, c->vpermb_lut_h3);
#else
    const __m512i ap0 = _mm512_shuffle_epi8(c->aq_lut_h3, _mm512_and_si512(s0, c->mask03));
    const __m512i ap1 = _mm512_shuffle_epi8(c->aq_lut_h3, _mm512_and_si512(s1, c->mask03));
#endif
    const __m512i aq0 = td_avx512_mask_sub_inplace(ap0, kn0, c->mask08);
    const __m512i aq1 = td_avx512_mask_sub_inplace(ap1, kn1, c->mask08);
    const __m512i x0  = td_avx512_load_twist(yq +  0, yt +  0, td_load_tw16(tw_grp + 0));
    const __m512i x1  = td_avx512_load_twist(yq + 64, yt + 64, td_load_tw16(tw_grp + 2));
    return td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1, x0, x1, c->zero, c->ones_16);
}

static inline __m512i td_avx512_dot128_h4(const uint8_t * qs_grp, const uint8_t * tw_grp, const int8_t * yq, const int8_t * yt, const td_avx512_consts * c) {
    const __m512i raw  = td_avx512_loadu_once((const void *) qs_grp);
    const __m512i u_ev = _mm512_and_si512(raw, c->mask0f);
    const __m512i u_od = _mm512_and_si512(_mm512_srli_epi16(raw, 4), c->mask0f);
    const __m512i x0   = td_avx512_load_twist(yq +  0, yt +  0, td_load_tw16(tw_grp + 0));
    const __m512i x1   = td_avx512_load_twist(yq + 64, yt + 64, td_load_tw16(tw_grp + 2));
    const __m512i x_ev = _mm512_shuffle_i64x2(x0, x1, 0x88);
    const __m512i x_od = _mm512_shuffle_i64x2(x0, x1, 0xDD);
#if defined(TD_HAVE_AVX512_VNNI)
    const __m512i as15 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), c->mask0f, x0), c->mask0f, x1);
    const __m512i au   = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), u_ev, x_ev), u_od, x_od);
    return _mm512_sub_epi32(_mm512_add_epi32(au, au), as15);
#else
    const __mmask64 kn_ev = _mm512_testn_epi8_mask(u_ev, c->mask08);
    const __mmask64 kn_od = _knot_mask64(_mm512_movepi8_mask(raw));
    const __m512i aq_ev = _mm512_shuffle_epi8(c->aq_lut_h4, u_ev);
    const __m512i aq_od = _mm512_shuffle_epi8(c->aq_lut_h4, u_od);
    return td_avx512_dot128_signed_pair(aq_ev, aq_od, kn_ev, kn_od, x_ev, x_od, c->zero, c->ones_16);
#endif
}

static inline __m512i td_avx512_dot128_h5(const uint8_t * ql_grp, const uint8_t * qh_grp, const uint8_t * tw_grp, const int8_t * yq, const int8_t * yt, const td_avx512_consts * c) {
    const __m512i qh   = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) qh_grp));
    const __m512i raw  = td_avx512_loadu_once((const void *) ql_grp);
    const __m512i l_ev = _mm512_and_si512(raw, c->mask0f);
    const __m512i l_od = _mm512_and_si512(_mm512_srli_epi16(raw, 4), c->mask0f);
    const __m512i x0   = td_avx512_load_twist(yq +  0, yt +  0, td_load_tw16(tw_grp + 0));
    const __m512i x1   = td_avx512_load_twist(yq + 64, yt + 64, td_load_tw16(tw_grp + 2));
    const __m512i x_ev = _mm512_shuffle_i64x2(x0, x1, 0x88);
    const __m512i x_od = _mm512_shuffle_i64x2(x0, x1, 0xDD);
#if defined(TD_HAVE_AVX512_VNNI)
    const __mmask64 kh_ev = _mm512_test_epi8_mask(qh, c->qh_bit_even);
    const __mmask64 kh_od = _mm512_test_epi8_mask(qh, c->qh_bit_odd);
    const __m512i u_ev = _mm512_mask_add_epi8(l_ev, kh_ev, l_ev, c->mask10);
    const __m512i u_od = _mm512_mask_add_epi8(l_od, kh_od, l_od, c->mask10);
    const __m512i as31 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), c->mask1f, x0), c->mask1f, x1);
    const __m512i au   = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(td_avx512_zero(), u_ev, x_ev), u_od, x_od);
    return _mm512_sub_epi32(_mm512_add_epi32(au, au), as31);
#else
    const __mmask64 kn_ev = _mm512_testn_epi8_mask(qh, c->qh_bit_even);
    const __mmask64 kn_od = _mm512_testn_epi8_mask(qh, c->qh_bit_odd);
    const __m512i le2  = _mm512_add_epi8(l_ev, l_ev);
    const __m512i lo2  = _mm512_add_epi8(l_od, l_od);
    const __m512i aq_ev = _mm512_mask_sub_epi8(_mm512_add_epi8(le2, c->ones_u8), kn_ev, c->mask1f, le2);
    const __m512i aq_od = _mm512_mask_sub_epi8(_mm512_add_epi8(lo2, c->ones_u8), kn_od, c->mask1f, lo2);
    return td_avx512_dot128_signed_pair(aq_ev, aq_od, kn_ev, kn_od, x_ev, x_od, c->zero, c->ones_16);
#endif
}

// Contiguous-order sign-magnitude unpackers for batch prefill (decode once per row, reuse across tokens).
static inline void td_avx512_unpack_aq_kn_grp128(
        int k_bits, const uint8_t * qs, int grp, const td_avx512_consts * c,
        __m512i * aq0, __m512i * aq1, __mmask64 * kn0, __mmask64 * kn1) {
    if (k_bits == 4) {
        const __m512i raw = td_avx512_loadu_once((const void *) (qs + grp * 64));
        const __m512i lo  = _mm512_and_si512(raw, c->mask0f);
        const __m512i hi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), c->mask0f);
        const __m512i u0  = _mm512_permutex2var_epi64(lo, c->perm_h4_lo, hi);
        const __m512i u1  = _mm512_permutex2var_epi64(lo, c->perm_h4_hi, hi);
        *kn0 = _mm512_testn_epi8_mask(u0, c->mask08);
        *kn1 = _mm512_testn_epi8_mask(u1, c->mask08);
        *aq0 = _mm512_shuffle_epi8(c->aq_lut_h4, u0);
        *aq1 = _mm512_shuffle_epi8(c->aq_lut_h4, u1);
    } else if (k_bits == 5) {
        const __m512i qh  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + 128 + grp * 16)));
        const __m512i raw = td_avx512_loadu_once((const void *) (qs + grp * 64));
        const __m512i lo  = _mm512_and_si512(raw, c->mask0f);
        const __m512i hi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), c->mask0f);
        const __m512i l0  = _mm512_permutex2var_epi64(lo, c->perm_h4_lo, hi);
        const __m512i l1  = _mm512_permutex2var_epi64(lo, c->perm_h4_hi, hi);
        const __mmask64 k0 = _mm512_testn_epi8_mask(qh, c->qh_bit_lo);
        const __mmask64 k1 = _mm512_testn_epi8_mask(qh, c->qh_bit_hi);
        const __m512i l0_2 = _mm512_add_epi8(l0, l0);
        const __m512i l1_2 = _mm512_add_epi8(l1, l1);
        *kn0 = k0;
        *kn1 = k1;
        *aq0 = _mm512_mask_sub_epi8(_mm512_add_epi8(l0_2, c->ones_u8), k0, c->mask1f, l0_2);
        *aq1 = _mm512_mask_sub_epi8(_mm512_add_epi8(l1_2, c->ones_u8), k1, c->mask1f, l1_2);
    } else if (k_bits == 3) {
        const __m512i qh = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + 64 + grp * 16)));
        const __m512i r0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + grp * 32 +  0)));
        const __m512i r1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + grp * 32 + 16)));
        const __m512i l0 = _mm512_and_si512(_mm512_srlv_epi16(r0, c->shift_k2), c->mask03);
        const __m512i l1 = _mm512_and_si512(_mm512_srlv_epi16(r1, c->shift_k2), c->mask03);
        const __mmask64 k0 = _mm512_testn_epi8_mask(qh, c->qh_bit_lo);
        const __mmask64 k1 = _mm512_testn_epi8_mask(qh, c->qh_bit_hi);
        const __m512i l0_2 = _mm512_add_epi8(l0, l0);
        const __m512i l1_2 = _mm512_add_epi8(l1, l1);
        *kn0 = k0;
        *kn1 = k1;
        *aq0 = _mm512_mask_sub_epi8(_mm512_add_epi8(l0_2, c->ones_u8), k0, c->mask07, l0_2);
        *aq1 = _mm512_mask_sub_epi8(_mm512_add_epi8(l1_2, c->ones_u8), k1, c->mask07, l1_2);
    } else if (k_bits == 2) {
        const __m512i r0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + grp * 32 +  0)));
        const __m512i r1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + grp * 32 + 16)));
        const __m512i u0 = _mm512_and_si512(_mm512_srlv_epi16(r0, c->shift_k2), c->mask03);
        const __m512i u1 = _mm512_and_si512(_mm512_srlv_epi16(r1, c->shift_k2), c->mask03);
        *kn0 = _mm512_testn_epi8_mask(u0, c->mask02);
        *kn1 = _mm512_testn_epi8_mask(u1, c->mask02);
        *aq0 = _mm512_shuffle_epi8(c->aq_lut_h2, u0);
        *aq1 = _mm512_shuffle_epi8(c->aq_lut_h2, u1);
    } else {
        const __m512i qh = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (qs + grp * 16)));
        *kn0 = _mm512_testn_epi8_mask(qh, c->qh_bit_lo);
        *kn1 = _mm512_testn_epi8_mask(qh, c->qh_bit_hi);
        *aq0 = c->ones_u8;
        *aq1 = c->ones_u8;
    }
}

#if defined(TD_HAVE_AVX512_VBMI)
// Pre-biased unsigned F24 coordinate tables (w + 2 in [0, 4]) for direct vpdpbusd without sign-transfer.
static const uint8_t TD_F24_U8_W0[64] = {
    3,3,3,3,3,3,3,3, 4,2,2,2,2,2,2,2,
    0,0,0,0,0,4,2,2, 2,2,2,2,1,1,1,1,
    1,1,1,1,1,1,1,1, 0,2,2,2,2,2,2,2,
    4,4,4,4,4,0,2,2, 2,2,2,2,3,3,3,3,
};
static const uint8_t TD_F24_U8_W1[64] = {
    3,3,3,3,1,1,1,1, 2,4,2,2,0,0,0,0,
    2,2,2,2,0,0,2,2, 1,1,1,1,2,2,2,2,
    1,1,1,1,3,3,3,3, 2,0,2,2,4,4,4,4,
    2,2,2,2,4,4,2,2, 3,3,3,3,2,2,2,2,
};
static const uint8_t TD_F24_U8_W2[64] = {
    3,3,1,1,3,3,1,1, 2,2,4,2,2,0,4,2,
    2,0,4,2,2,2,0,4, 2,1,3,2,2,1,3,2,
    1,1,3,3,1,1,3,3, 2,2,0,2,2,4,0,2,
    2,4,0,2,2,2,4,0, 2,3,1,2,2,3,1,2,
};
static const uint8_t TD_F24_U8_W3[64] = {
    3,1,3,1,3,1,3,1, 2,2,2,4,0,2,2,4,
    0,2,2,4,2,2,0,0, 1,2,2,3,1,2,2,3,
    1,3,1,3,1,3,1,3, 2,2,2,0,4,2,2,0,
    4,2,2,0,2,2,4,4, 3,2,2,1,3,2,2,1,
};

static const uint8_t TD_F24_MAP_LO[64] = {
     0,63, 0, 1, 1, 2, 2,63,  3,63, 3, 4, 4, 5, 5,63,
     6,63, 6, 7, 7, 8, 8,63,  9,63, 9,10,10,11,11,63,
    12,63,12,13,13,14,14,63, 15,63,15,16,16,17,17,63,
    18,63,18,19,19,20,20,63, 21,63,21,22,22,23,23,63,
};
static const uint8_t TD_F24_MAP_HI[64] = {
    24,63,24,25,25,26,26,63, 27,63,27,28,28,29,29,63,
    30,63,30,31,31,32,32,63, 33,63,33,34,34,35,35,63,
    36,63,36,37,37,38,38,63, 39,63,39,40,40,41,41,63,
    42,63,42,43,43,44,44,63, 45,63,45,46,46,47,47,63,
};
static const uint16_t TD_F24_SH_U16[32] = {
    0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
    0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
};

typedef struct {
    __m512i tbl0, tbl1, tbl2, tbl3;
    __m512i map_lo, map_hi, sh_u16, mask63;
} td_avx512_f24_consts;

static inline td_avx512_f24_consts td_make_avx512_f24_consts(void) {
    td_avx512_f24_consts f;
    f.tbl0   = _mm512_loadu_si512((const void *) TD_F24_U8_W0);
    f.tbl1   = _mm512_loadu_si512((const void *) TD_F24_U8_W1);
    f.tbl2   = _mm512_loadu_si512((const void *) TD_F24_U8_W2);
    f.tbl3   = _mm512_loadu_si512((const void *) TD_F24_U8_W3);
    f.map_lo = _mm512_loadu_si512((const void *) TD_F24_MAP_LO);
    f.map_hi = _mm512_loadu_si512((const void *) TD_F24_MAP_HI);
    f.sh_u16 = _mm512_loadu_si512((const void *) TD_F24_SH_U16);
    f.mask63 = _mm512_set1_epi16(63);
    return f;
}

static inline void td_avx512_decode_f24_block_u8(const uint8_t * qs48, const td_avx512_f24_consts * f, __m512i out[4]) {
    const __m256i lo32 = _mm256_loadu_si256((const __m256i *) qs48);
    const __m128i hi16 = _mm_loadu_si128((const __m128i *) (qs48 + 32));
    const __m512i raw  = _mm512_inserti32x4(_mm512_zextsi256_si512(lo32), hi16, 2);
    const __m512i u0   = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(f->map_lo, raw), f->sh_u16), f->mask63);
    const __m512i u1   = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(f->map_hi, raw), f->sh_u16), f->mask63);
    const __m512i idx  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(u0)), _mm512_cvtepi16_epi8(u1), 1);

    const __m512i w0 = _mm512_permutexvar_epi8(idx, f->tbl0);
    const __m512i w1 = _mm512_permutexvar_epi8(idx, f->tbl1);
    const __m512i w2 = _mm512_permutexvar_epi8(idx, f->tbl2);
    const __m512i w3 = _mm512_permutexvar_epi8(idx, f->tbl3);

    const __m512i p01_lo = _mm512_unpacklo_epi8(w0, w1);
    const __m512i p01_hi = _mm512_unpackhi_epi8(w0, w1);
    const __m512i p23_lo = _mm512_unpacklo_epi8(w2, w3);
    const __m512i p23_hi = _mm512_unpackhi_epi8(w2, w3);
    const __m512i t0 = _mm512_unpacklo_epi16(p01_lo, p23_lo);
    const __m512i t1 = _mm512_unpackhi_epi16(p01_lo, p23_lo);
    const __m512i t2 = _mm512_unpacklo_epi16(p01_hi, p23_hi);
    const __m512i t3 = _mm512_unpackhi_epi16(p01_hi, p23_hi);
    const __m512i a0 = _mm512_shuffle_i64x2(t0, t1, 0x44);
    const __m512i a1 = _mm512_shuffle_i64x2(t2, t3, 0x44);
    const __m512i a2 = _mm512_shuffle_i64x2(t0, t1, 0xEE);
    const __m512i a3 = _mm512_shuffle_i64x2(t2, t3, 0xEE);
    out[0] = _mm512_shuffle_i64x2(a0, a1, 0x88);
    out[1] = _mm512_shuffle_i64x2(a0, a1, 0xDD);
    out[2] = _mm512_shuffle_i64x2(a2, a3, 0x88);
    out[3] = _mm512_shuffle_i64x2(a2, a3, 0xDD);
}
#else
static inline __m128i td_load_f24_16_s8(const uint8_t * qs3) {
    const uint32_t p = (uint32_t) qs3[0] | ((uint32_t) qs3[1] << 8) | ((uint32_t) qs3[2] << 16);
    return _mm_set_epi32(
        (int32_t) td_f24_lut[(p >> 18) & 63u], (int32_t) td_f24_lut[(p >> 12) & 63u],
        (int32_t) td_f24_lut[(p >>  6) & 63u], (int32_t) td_f24_lut[ p        & 63u]);
}

static inline __m512i td_avx512_load_f24_64_s8(const uint8_t * qs12) {
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(td_load_f24_16_s8(qs12 + 0)), td_load_f24_16_s8(qs12 + 3), 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(td_load_f24_16_s8(qs12 + 6)), td_load_f24_16_s8(qs12 + 9), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
#endif

// Pack 4 LUT entries at a time in registers to avoid both vpgatherdd and stack store-forwarding stalls.
static inline __m128i td_load_f600_16_s8(const uint8_t * qs4) {
    return _mm_set_epi32(
        (int32_t) td_f600_lut[qs4[3]], (int32_t) td_f600_lut[qs4[2]],
        (int32_t) td_f600_lut[qs4[1]], (int32_t) td_f600_lut[qs4[0]]);
}

static inline __m512i td_avx512_load_f600_64_s8(const uint8_t * qs16) {
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(td_load_f600_16_s8(qs16 +  0)), td_load_f600_16_s8(qs16 +  4), 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(td_load_f600_16_s8(qs16 +  8)), td_load_f600_16_s8(qs16 + 12), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m512i td_avx512_dot128_s8_signed(
        __m512i w0, __m512i w1, const int8_t * yq, __m512i zero, __m512i ones_16) {
    const __m512i aw0 = _mm512_abs_epi8(w0);
    const __m512i aw1 = _mm512_abs_epi8(w1);
    const __mmask64 kn0 = _mm512_movepi8_mask(w0);
    const __mmask64 kn1 = _mm512_movepi8_mask(w1);
    const __m512i x0  = _mm512_loadu_si512((const void *) (yq +  0));
    const __m512i x1  = _mm512_loadu_si512((const void *) (yq + 64));
    return td_avx512_dot128_signed_pair(aw0, aw1, kn0, kn1, x0, x1, zero, ones_16);
}

#if defined(TD_HAVE_AVX512_VNNI)
// 256-bit AVX-512VL + VNNI helpers for TD_F600 (avoids 512-bit cross-lane vinserti64x4 assembly).
static inline __m256i td_vl_set_m128i(__m128i hi, __m128i lo) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline void td_vl_hsum2_256(__m256i a0, __m256i a1, int32_t * out0, int32_t * out1) {
    const __m256i t = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m128i x = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128i s = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
    *out0 = _mm_cvtsi128_si32(s);
    *out1 = _mm_extract_epi32(s, 1);
}

static inline __m128i td_vl_hsum4_256(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    const __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    const __m256i s  = _mm256_add_epi32(_mm256_unpacklo_epi64(t0, t1), _mm256_unpackhi_epi64(t0, t1));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

static inline __m256i td_vl_load_f600_32_s8(const uint8_t * qs8) {
    return td_vl_set_m128i(td_load_f600_16_s8(qs8 + 4), td_load_f600_16_s8(qs8 + 0));
}

static inline __m256i td_vl_dot128_f600(const uint8_t * qs32, const int8_t * yq) {
    const __m256i z  = _mm256_setzero_si256();
    const __m256i w0 = td_vl_load_f600_32_s8(qs32 +  0);
    const __m256i w1 = td_vl_load_f600_32_s8(qs32 +  8);
    const __m256i w2 = td_vl_load_f600_32_s8(qs32 + 16);
    const __m256i w3 = td_vl_load_f600_32_s8(qs32 + 24);
    const __m256i x0 = _mm256_loadu_si256((const __m256i *) (yq +  0));
    const __m256i x1 = _mm256_loadu_si256((const __m256i *) (yq + 32));
    const __m256i x2 = _mm256_loadu_si256((const __m256i *) (yq + 64));
    const __m256i x3 = _mm256_loadu_si256((const __m256i *) (yq + 96));
    const __m256i a0 = _mm256_dpbusd_epi32(
        _mm256_dpbusd_epi32(z, _mm256_abs_epi8(w0), _mm256_mask_sub_epi8(x0, _mm256_movepi8_mask(w0), z, x0)),
        _mm256_abs_epi8(w2), _mm256_mask_sub_epi8(x2, _mm256_movepi8_mask(w2), z, x2));
    const __m256i a1 = _mm256_dpbusd_epi32(
        _mm256_dpbusd_epi32(z, _mm256_abs_epi8(w1), _mm256_mask_sub_epi8(x1, _mm256_movepi8_mask(w1), z, x1)),
        _mm256_abs_epi8(w3), _mm256_mask_sub_epi8(x3, _mm256_movepi8_mask(w3), z, x3));
    return _mm256_add_epi32(a0, a1);
}
#endif

#elif defined(__AVX2__)

static inline __m256i td_mm256_set_m128i(__m128i hi, __m128i lo) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline int32_t td_hsum256_epi32(__m256i v) {
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i s1 = _mm_add_epi32(lo, hi);
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s3);
}

static inline void td_hsum2_256(__m256i a0, __m256i a1, int32_t * out0, int32_t * out1) {
    const __m256i t = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m128i x = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128i s = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
    *out0 = _mm_cvtsi128_si32(s);
    *out1 = _mm_extract_epi32(s, 1);
}

static inline __m128i td_hsum4_256(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    const __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    const __m256i s  = _mm256_add_epi32(_mm256_unpacklo_epi64(t0, t1), _mm256_unpackhi_epi64(t0, t1));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

static inline float td_hsum128_ps(__m128 v) {
    const __m128 s1 = _mm_add_ps(v, _mm_movehl_ps(v, v));
    const __m128 s2 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s2);
}

static inline __m128 td_cvt4_fp16_ps(const ggml_half d0[2], const ggml_half d1[2]) {
#if defined(__F16C__)
    uint32_t u0, u1;
    memcpy(&u0, d0, 4);
    memcpy(&u1, d1, 4);
    return _mm_cvtph_ps(_mm_set_epi32(0, 0, (int32_t) u1, (int32_t) u0));
#else
    return _mm_set_ps(td_fp16_to_fp32(d1[1]), td_fp16_to_fp32(d1[0]), td_fp16_to_fp32(d0[1]), td_fp16_to_fp32(d0[0]));
#endif
}

// Compute 4 x 8-lane sign-bit twist masks from 4 twist bytes (32 bits) using 1 vpsllvd + 3 vpslld.
// Bit j (0..31) of tw32 lands in bit 31 of dword (j % 8) of twm[j / 8], directly driving vblendvps.
static inline void td_avx2_tw_masks128(const uint8_t * tw_grp, __m256i tw_sh, __m256 twm[4]) {
    uint32_t tw32;
    memcpy(&tw32, tw_grp, sizeof(tw32));
    const __m256i v3 = _mm256_sllv_epi32(_mm256_set1_epi32((int32_t) tw32), tw_sh);
    twm[0] = _mm256_castsi256_ps(_mm256_slli_epi32(v3, 24));
    twm[1] = _mm256_castsi256_ps(_mm256_slli_epi32(v3, 16));
    twm[2] = _mm256_castsi256_ps(_mm256_slli_epi32(v3,  8));
    twm[3] = _mm256_castsi256_ps(v3);
}

static inline __m256i td_avx2_blend32_epi8(const int8_t * yq, const int8_t * yt, __m256 twm) {
    const __m256 fq = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *) yq));
    const __m256 ft = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *) yt));
    return _mm256_castps_si256(_mm256_blendv_ps(fq, ft, twm));
}

// Dual-dot AVX2 H-Twist helper: combines 2*dot(u, x) - (2^k - 1)*sum(x) in int16 before a single vpmaddwd.
// Exact with zero int16 overflow at |y| <= 127: K<=4 max |2*pu| = 30480 <= 32767; K=5 max |2*pu01| = 31496 <= 32767.
static inline __m256i td_avx2_dot128_u_htwist(
        int k_bits, const __m256i u[4], const uint8_t * tw_grp,
        const int8_t * yq, const int8_t * yt,
        __m256i tw_sh, __m256i ones_u8, __m256i ones_16) {
    (void) ones_u8;
    const __m256i mo_u8 = _mm256_set1_epi8((char) ((1 << k_bits) - 1));
    __m256 twm[4];
    td_avx2_tw_masks128(tw_grp, tw_sh, twm);

    const __m256i x0 = td_avx2_blend32_epi8(yq +  0, yt +  0, twm[0]);
    const __m256i x1 = td_avx2_blend32_epi8(yq + 32, yt + 32, twm[1]);
    const __m256i pu01 = _mm256_add_epi16(_mm256_maddubs_epi16(u[0], x0), _mm256_maddubs_epi16(u[1], x1));
    const __m256i ps01 = _mm256_add_epi16(_mm256_maddubs_epi16(mo_u8, x0), _mm256_maddubs_epi16(mo_u8, x1));

    const __m256i x2 = td_avx2_blend32_epi8(yq + 64, yt + 64, twm[2]);
    const __m256i x3 = td_avx2_blend32_epi8(yq + 96, yt + 96, twm[3]);
    const __m256i pu23 = _mm256_add_epi16(_mm256_maddubs_epi16(u[2], x2), _mm256_maddubs_epi16(u[3], x3));
    const __m256i ps23 = _mm256_add_epi16(_mm256_maddubs_epi16(mo_u8, x2), _mm256_maddubs_epi16(mo_u8, x3));

    __m256i p;
    if (k_bits <= 4) {
        const __m256i pu = _mm256_add_epi16(pu01, pu23);
        const __m256i ps = _mm256_add_epi16(ps01, ps23);
        p = _mm256_sub_epi16(_mm256_add_epi16(pu, pu), ps);
    } else {
        const __m256i p01 = _mm256_sub_epi16(_mm256_add_epi16(pu01, pu01), ps01);
        const __m256i p23 = _mm256_sub_epi16(_mm256_add_epi16(pu23, pu23), ps23);
        p = _mm256_add_epi16(p01, p23);
    }
    return _mm256_madd_epi16(p, ones_16);
}

// Sign-transfer AVX2 dot for batch prefill: aq/sq/twm are unpacked once per row and reused across tokens.
static inline __m256i td_avx2_dot128_signed_htwist(
        const __m256i aq[4], const __m256i sq[4], const __m256 twm[4],
        const int8_t * yq, const int8_t * yt, __m256i ones_16) {
    const __m256i x0 = td_avx2_blend32_epi8(yq +  0, yt +  0, twm[0]);
    const __m256i x1 = td_avx2_blend32_epi8(yq + 32, yt + 32, twm[1]);
    const __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(aq[0], _mm256_sign_epi8(x0, sq[0])),
                                         _mm256_maddubs_epi16(aq[1], _mm256_sign_epi8(x1, sq[1])));

    const __m256i x2 = td_avx2_blend32_epi8(yq + 64, yt + 64, twm[2]);
    const __m256i x3 = td_avx2_blend32_epi8(yq + 96, yt + 96, twm[3]);
    const __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(aq[2], _mm256_sign_epi8(x2, sq[2])),
                                         _mm256_maddubs_epi16(aq[3], _mm256_sign_epi8(x3, sq[3])));

    return _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones_16);
}

typedef struct {
    __m256i ones_u8;
    __m256i ones_16;
    __m256i mask01;
    __m256i mask03;
    __m256i mask04;
    __m256i mask0f;
    __m256i mask10;
    __m256i mask1f;
    __m256i tw_sh;
} td_avx2_consts;

static inline td_avx2_consts td_make_avx2_consts(void) {
    td_avx2_consts c;
    c.ones_u8 = _mm256_set1_epi8(1);
    c.ones_16 = _mm256_set1_epi16(1);
    c.mask01  = _mm256_set1_epi8(0x01);
    c.mask03  = _mm256_set1_epi8(0x03);
    c.mask04  = _mm256_set1_epi8(0x04);
    c.mask0f  = _mm256_set1_epi8(0x0F);
    c.mask10  = _mm256_set1_epi8(0x10);
    c.mask1f  = _mm256_set1_epi8(0x1F);
    c.tw_sh   = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    return c;
}

static inline void td_avx2_unpack_u_h1(const uint8_t * qs_grp, const td_avx2_consts * c, __m256i u[4]) {
    const __m128i qh = _mm_loadu_si128((const __m128i *) qs_grp);
    const __m256i p  = td_mm256_set_m128i(_mm_srli_epi16(qh, 1), qh);
    u[0] = _mm256_and_si256(p, c->mask01);
    u[1] = _mm256_and_si256(_mm256_srli_epi16(p, 2), c->mask01);
    u[2] = _mm256_and_si256(_mm256_srli_epi16(p, 4), c->mask01);
    u[3] = _mm256_and_si256(_mm256_srli_epi16(p, 6), c->mask01);
}

static inline void td_avx2_unpack_u_h2(const uint8_t * qs_grp, const td_avx2_consts * c, __m256i u[4]) {
    const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs_grp +  0));
    const __m256i p0 = td_mm256_set_m128i(_mm_srli_epi16(r0, 2), r0);
    u[0] = _mm256_and_si256(p0, c->mask03);
    u[1] = _mm256_and_si256(_mm256_srli_epi16(p0, 4), c->mask03);
    const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs_grp + 16));
    const __m256i p1 = td_mm256_set_m128i(_mm_srli_epi16(r1, 2), r1);
    u[2] = _mm256_and_si256(p1, c->mask03);
    u[3] = _mm256_and_si256(_mm256_srli_epi16(p1, 4), c->mask03);
}

static inline void td_avx2_unpack_u_h3(const uint8_t * ql_grp, const uint8_t * qh_grp, const td_avx2_consts * c, __m256i u[4]) {
    const __m128i qh  = _mm_loadu_si128((const __m128i *) qh_grp);
    const __m256i hlo = td_mm256_set_m128i(_mm_slli_epi16(qh, 1), _mm_slli_epi16(qh, 2));
    const __m256i hhi = td_mm256_set_m128i(_mm_srli_epi16(qh, 3), _mm_srli_epi16(qh, 2));
    const __m128i r0  = _mm_loadu_si128((const __m128i *) (ql_grp +  0));
    const __m256i p0  = td_mm256_set_m128i(_mm_srli_epi16(r0, 2), r0);
    u[0] = _mm256_or_si256(_mm256_and_si256(p0, c->mask03), _mm256_and_si256(hlo, c->mask04));
    u[1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p0, 4), c->mask03), _mm256_and_si256(_mm256_srli_epi16(hlo, 2), c->mask04));
    const __m128i r1  = _mm_loadu_si128((const __m128i *) (ql_grp + 16));
    const __m256i p1  = td_mm256_set_m128i(_mm_srli_epi16(r1, 2), r1);
    u[2] = _mm256_or_si256(_mm256_and_si256(p1, c->mask03), _mm256_and_si256(hhi, c->mask04));
    u[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p1, 4), c->mask03), _mm256_and_si256(_mm256_srli_epi16(hhi, 2), c->mask04));
}

static inline void td_avx2_unpack_u_h4(const uint8_t * qs_grp, const td_avx2_consts * c, __m256i u[4]) {
    const __m256i r0  = _mm256_loadu_si256((const __m256i *) (qs_grp +  0));
    const __m256i lo0 = _mm256_and_si256(r0, c->mask0f);
    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), c->mask0f);
    u[0] = _mm256_permute2x128_si256(lo0, hi0, 0x20);
    u[1] = _mm256_permute2x128_si256(lo0, hi0, 0x31);
    const __m256i r1  = _mm256_loadu_si256((const __m256i *) (qs_grp + 32));
    const __m256i lo1 = _mm256_and_si256(r1, c->mask0f);
    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(r1, 4), c->mask0f);
    u[2] = _mm256_permute2x128_si256(lo1, hi1, 0x20);
    u[3] = _mm256_permute2x128_si256(lo1, hi1, 0x31);
}

static inline void td_avx2_unpack_u_h5(const uint8_t * ql_grp, const uint8_t * qh_grp, const td_avx2_consts * c, __m256i u[4]) {
    const __m128i qh  = _mm_loadu_si128((const __m128i *) qh_grp);
    const __m256i hlo = td_mm256_set_m128i(_mm_slli_epi16(qh, 3), _mm_slli_epi16(qh, 4));
    const __m256i hhi = td_mm256_set_m128i(_mm_srli_epi16(qh, 1), qh);
    const __m256i r0  = _mm256_loadu_si256((const __m256i *) (ql_grp +  0));
    const __m256i lo0 = _mm256_and_si256(r0, c->mask0f);
    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), c->mask0f);
    u[0] = _mm256_or_si256(_mm256_permute2x128_si256(lo0, hi0, 0x20), _mm256_and_si256(hlo, c->mask10));
    u[1] = _mm256_or_si256(_mm256_permute2x128_si256(lo0, hi0, 0x31), _mm256_and_si256(_mm256_srli_epi16(hlo, 2), c->mask10));
    const __m256i r1  = _mm256_loadu_si256((const __m256i *) (ql_grp + 32));
    const __m256i lo1 = _mm256_and_si256(r1, c->mask0f);
    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(r1, 4), c->mask0f);
    u[2] = _mm256_or_si256(_mm256_permute2x128_si256(lo1, hi1, 0x20), _mm256_and_si256(hhi, c->mask10));
    u[3] = _mm256_or_si256(_mm256_permute2x128_si256(lo1, hi1, 0x31), _mm256_and_si256(_mm256_srli_epi16(hhi, 2), c->mask10));
}

static inline void td_avx2_u_to_aq_sq(int k_bits, const __m256i u[4], __m256i aq[4], __m256i sq[4]) {
    const __m256i vmo = _mm256_set1_epi8((char) ((1 << k_bits) - 1));
    for (int i = 0; i < 4; ++i) {
        sq[i] = _mm256_sub_epi8(_mm256_add_epi8(u[i], u[i]), vmo);
        aq[i] = _mm256_abs_epi8(sq[i]);
    }
}

static inline __m256i td_avx2_load_f24_32_s8(const uint8_t * qs6) {
    const uint32_t p0 = (uint32_t) qs6[0] | ((uint32_t) qs6[1] << 8) | ((uint32_t) qs6[2] << 16);
    const uint32_t p1 = (uint32_t) qs6[3] | ((uint32_t) qs6[4] << 8) | ((uint32_t) qs6[5] << 16);
    const __m128i lo = _mm_set_epi32(
        (int32_t) td_f24_lut[(p0 >> 18) & 63u], (int32_t) td_f24_lut[(p0 >> 12) & 63u],
        (int32_t) td_f24_lut[(p0 >>  6) & 63u], (int32_t) td_f24_lut[ p0        & 63u]);
    const __m128i hi = _mm_set_epi32(
        (int32_t) td_f24_lut[(p1 >> 18) & 63u], (int32_t) td_f24_lut[(p1 >> 12) & 63u],
        (int32_t) td_f24_lut[(p1 >>  6) & 63u], (int32_t) td_f24_lut[ p1        & 63u]);
    return td_mm256_set_m128i(hi, lo);
}

static inline __m256i td_avx2_load_f600_32_s8(const uint8_t * qs8) {
    const __m128i lo = _mm_set_epi32(
        (int32_t) td_f600_lut[qs8[3]], (int32_t) td_f600_lut[qs8[2]],
        (int32_t) td_f600_lut[qs8[1]], (int32_t) td_f600_lut[qs8[0]]);
    const __m128i hi = _mm_set_epi32(
        (int32_t) td_f600_lut[qs8[7]], (int32_t) td_f600_lut[qs8[6]],
        (int32_t) td_f600_lut[qs8[5]], (int32_t) td_f600_lut[qs8[4]]);
    return td_mm256_set_m128i(hi, lo);
}

static inline __m256i td_avx2_dot128_s8_signed(const __m256i w[4], const int8_t * yq, __m256i ones_16) {
    const __m256i x0 = _mm256_loadu_si256((const __m256i *) (yq +  0));
    const __m256i x1 = _mm256_loadu_si256((const __m256i *) (yq + 32));
    const __m256i x2 = _mm256_loadu_si256((const __m256i *) (yq + 64));
    const __m256i x3 = _mm256_loadu_si256((const __m256i *) (yq + 96));
    // Max |w| <= 30 (F600) and |y| <= 127: 4 * (30 * 127 * 2) = 30480 <= 32767.
    const __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w[0]), _mm256_sign_epi8(x0, w[0])),
                                         _mm256_maddubs_epi16(_mm256_abs_epi8(w[1]), _mm256_sign_epi8(x1, w[1])));
    const __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w[2]), _mm256_sign_epi8(x2, w[2])),
                                         _mm256_maddubs_epi16(_mm256_abs_epi8(w[3]), _mm256_sign_epi8(x3, w[3])));
    return _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones_16);
}

#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

static const uint8_t TD_TW4_MASK[16][16] = {
    {0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00},
    {0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00},
    {0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00},
    {0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00},
    {0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00},
    {0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00},
    {0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00},
    {0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00},
    {0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF},
    {0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF},
    {0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF},
    {0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF},
    {0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF},
    {0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF},
    {0x00,0x00,0x00,0x00, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF},
    {0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF},
};

static inline void td_neon_dot_stripe(
        uint8x16_t u, int8x16_t v_max_odd, uint32_t tw_nib,
        const int8_t * yq, const int8_t * yt, int32x4_t * acc) {
    const int8x16_t q = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(u, 1)), v_max_odd);
    const int8x16_t y = vbslq_s8(vld1q_u8(TD_TW4_MASK[tw_nib]), vld1q_s8(yt), vld1q_s8(yq));
    *acc = vdotq_s32(*acc, q, y);
}

#else

static inline int32_t td_scalar_dot16_htwist(
        const uint8_t u[16], int max_odd, uint32_t tw_nib, const int8_t * yq, const int8_t * yt) {
    int32_t sum = 0;
    for (int c = 0; c < 4; ++c) {
        const int8_t * ysrc = ((tw_nib >> c) & 1u) ? (yt + 4*c) : (yq + 4*c);
        for (int l = 0; l < 4; ++l) {
            sum += (2 * (int32_t) u[4*c + l] - max_odd) * (int32_t) ysrc[l];
        }
    }
    return sum;
}

#endif

#if !defined(TD_HAVE_AVX512) && !defined(__AVX2__)
static inline uint64_t td_load_tw64(const uint8_t tw[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t) tw[i]) << (8 * i);
    }
    return v;
}
#endif

// ============================================================================
// H-Twist vec_dot Kernels (H4, H5, H3, H2, H1)
// ============================================================================

#if defined(TD_HAVE_AVX512)
#define TD_AVX512_HTWIST_VEC_DOT_LOOP(DOT_GRP) do { \
    const td_avx512_consts c = td_make_avx512_consts(); \
    __m128 vsumf = _mm_setzero_ps(); \
    int ib = 0; \
    for (; ib + 1 < nb; ib += 2) { \
        const __m512i c0 = DOT_GRP(x[ib + 0], y[ib + 0], 0, &c); \
        const __m512i c1 = DOT_GRP(x[ib + 0], y[ib + 0], 1, &c); \
        const __m512i c2 = DOT_GRP(x[ib + 1], y[ib + 1], 0, &c); \
        const __m512i c3 = DOT_GRP(x[ib + 1], y[ib + 1], 1, &c); \
        const __m128i dots = td_hsum4_512(c0, c1, c2, c3); \
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d); \
        const __m128  vdy  = td_load4_f32_pair(y[ib].d, y[ib + 1].d); \
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf); \
    } \
    sumf = td_hsum128_ps(vsumf); \
    if (ib < nb) { \
        const __m512i c0 = DOT_GRP(x[ib], y[ib], 0, &c); \
        const __m512i c1 = DOT_GRP(x[ib], y[ib], 1, &c); \
        int32_t s0, s1; \
        td_hsum2_512(c0, c1, &s0, &s1); \
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0; \
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1; \
    } \
} while (0)

#define TD_DOT512_H1(xb, yb, g, cp) td_avx512_dot128_h1((xb).qs + (g)*16, (xb).tw + (g)*4, (yb).qs + (g)*128, (yb).qt + (g)*128, (cp))
#define TD_DOT512_H2(xb, yb, g, cp) td_avx512_dot128_h2((xb).qs + (g)*32, (xb).tw + (g)*4, (yb).qs + (g)*128, (yb).qt + (g)*128, (cp))
#define TD_DOT512_H3(xb, yb, g, cp) td_avx512_dot128_h3((xb).qs + (g)*32, (xb).qs + 64 + (g)*16, (xb).tw + (g)*4, (yb).qs + (g)*128, (yb).qt + (g)*128, (cp))
#define TD_DOT512_H4(xb, yb, g, cp) td_avx512_dot128_h4((xb).qs + (g)*64, (xb).tw + (g)*4, (yb).qs + (g)*128, (yb).qt + (g)*128, (cp))
#define TD_DOT512_H5(xb, yb, g, cp) td_avx512_dot128_h5((xb).qs + (g)*64, (xb).qs + 128 + (g)*16, (xb).tw + (g)*4, (yb).qs + (g)*128, (yb).qt + (g)*128, (cp))

#elif defined(__AVX2__)
#define TD_AVX2_HTWIST_VEC_DOT_LOOP(K_BITS, UNPACK_GRP) do { \
    const td_avx2_consts c = td_make_avx2_consts(); \
    __m128 vsumf = _mm_setzero_ps(); \
    int ib = 0; \
    for (; ib + 1 < nb; ib += 2) { \
        __m256i u[4]; \
        UNPACK_GRP(x[ib], 0, &c, u); \
        const __m256i c0 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib].tw + 0, y[ib].qs +   0, y[ib].qt +   0, c.tw_sh, c.ones_u8, c.ones_16); \
        UNPACK_GRP(x[ib], 1, &c, u); \
        const __m256i c1 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib].tw + 4, y[ib].qs + 128, y[ib].qt + 128, c.tw_sh, c.ones_u8, c.ones_16); \
        UNPACK_GRP(x[ib + 1], 0, &c, u); \
        const __m256i c2 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib + 1].tw + 0, y[ib + 1].qs +   0, y[ib + 1].qt +   0, c.tw_sh, c.ones_u8, c.ones_16); \
        UNPACK_GRP(x[ib + 1], 1, &c, u); \
        const __m256i c3 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib + 1].tw + 4, y[ib + 1].qs + 128, y[ib + 1].qt + 128, c.tw_sh, c.ones_u8, c.ones_16); \
        const __m128i dots = td_hsum4_256(c0, c1, c2, c3); \
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d); \
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]); \
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf); \
    } \
    sumf = td_hsum128_ps(vsumf); \
    if (ib < nb) { \
        __m256i u[4]; \
        UNPACK_GRP(x[ib], 0, &c, u); \
        const __m256i c0 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib].tw + 0, y[ib].qs +   0, y[ib].qt +   0, c.tw_sh, c.ones_u8, c.ones_16); \
        UNPACK_GRP(x[ib], 1, &c, u); \
        const __m256i c1 = td_avx2_dot128_u_htwist((K_BITS), u, x[ib].tw + 4, y[ib].qs + 128, y[ib].qt + 128, c.tw_sh, c.ones_u8, c.ones_16); \
        int32_t s0, s1; \
        td_hsum2_256(c0, c1, &s0, &s1); \
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0; \
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1; \
    } \
} while (0)

#define TD_UNPACK256_H1(blk, grp, cp, u) td_avx2_unpack_u_h1((blk).qs + (grp)*16, (cp), (u))
#define TD_UNPACK256_H2(blk, grp, cp, u) td_avx2_unpack_u_h2((blk).qs + (grp)*32, (cp), (u))
#define TD_UNPACK256_H3(blk, grp, cp, u) td_avx2_unpack_u_h3((blk).qs + (grp)*32, (blk).qs + 64 + (grp)*16, (cp), (u))
#define TD_UNPACK256_H4(blk, grp, cp, u) td_avx2_unpack_u_h4((blk).qs + (grp)*64, (cp), (u))
#define TD_UNPACK256_H5(blk, grp, cp, u) td_avx2_unpack_u_h5((blk).qs + (grp)*64, (blk).qs + 128 + (grp)*16, (cp), (u))
#endif

void ggml_vec_dot_td_h4_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_h4    * GGML_RESTRICT x = (const block_td_h4    *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    TD_AVX512_HTWIST_VEC_DOT_LOOP(TD_DOT512_H4);
#elif defined(__AVX2__)
    TD_AVX2_HTWIST_VEC_DOT_LOOP(4, TD_UNPACK256_H4);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t vmo  = vdupq_n_s8(15);
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*64;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            for (int g = 0; g < 4; ++g) {
                const uint8x16_t raw = vld1q_u8(qs + g*16);
                td_neon_dot_stripe(vandq_u8(raw, m0f), vmo, (tw32 >> (8*g + 0)) & 15u, yq + g*32 +  0, yt + g*32 +  0, &acc0);
                td_neon_dot_stripe(vshrq_n_u8(raw, 4), vmo, (tw32 >> (8*g + 4)) & 15u, yq + g*32 + 16, yt + g*32 + 16, &acc1);
            }
            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*64;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32_t sumi = 0;
            for (int g = 0; g < 4; ++g) {
                const uint8_t * ptr = qs + g*16;
                uint8_t u0[16], u1[16];
                for (int i = 0; i < 16; ++i) {
                    u0[i] = ptr[i] & 0x0Fu;
                    u1[i] = ptr[i] >> 4;
                }
                sumi += td_scalar_dot16_htwist(u0, 15, (tw32 >> (8*g + 0)) & 15u, yq + g*32 +  0, yt + g*32 +  0);
                sumi += td_scalar_dot16_htwist(u1, 15, (tw32 >> (8*g + 4)) & 15u, yq + g*32 + 16, yt + g*32 + 16);
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_td_h5_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_h5    * GGML_RESTRICT x = (const block_td_h5    *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    TD_AVX512_HTWIST_VEC_DOT_LOOP(TD_DOT512_H5);
#elif defined(__AVX2__)
    TD_AVX2_HTWIST_VEC_DOT_LOOP(5, TD_UNPACK256_H5);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m10 = vdupq_n_u8(0x10);
    const int8x16_t vmo  = vdupq_n_s8(31);
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * ql = x[ib].qs + grp*64;
            const uint8_t * qh = x[ib].qs + 128 + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            const uint8x16_t hraw = vld1q_u8(qh);
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);

            const uint8x16_t l0 = vld1q_u8(ql +  0);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l0, m0f), vandq_u8(vshlq_n_u8(hraw, 4), m10)), vmo, (tw32 >>  0) & 15u, yq +   0, yt +   0, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(hraw, 3), m10)), vmo, (tw32 >>  4) & 15u, yq +  16, yt +  16, &acc1);
            const uint8x16_t l1 = vld1q_u8(ql + 16);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l1, m0f), vandq_u8(vshlq_n_u8(hraw, 2), m10)), vmo, (tw32 >>  8) & 15u, yq +  32, yt +  32, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshlq_n_u8(hraw, 1), m10)), vmo, (tw32 >> 12) & 15u, yq +  48, yt +  48, &acc1);
            const uint8x16_t l2 = vld1q_u8(ql + 32);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l2, m0f), vandq_u8(hraw,                m10)), vmo, (tw32 >> 16) & 15u, yq +  64, yt +  64, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(hraw, 1), m10)), vmo, (tw32 >> 20) & 15u, yq +  80, yt +  80, &acc1);
            const uint8x16_t l3 = vld1q_u8(ql + 48);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l3, m0f), vandq_u8(vshrq_n_u8(hraw, 2), m10)), vmo, (tw32 >> 24) & 15u, yq +  96, yt +  96, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(hraw, 3), m10)), vmo, (tw32 >> 28) & 15u, yq + 112, yt + 112, &acc1);

            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * ql = x[ib].qs + grp*64;
            const uint8_t * qh = x[ib].qs + 128 + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32_t sumi = 0;
            for (int p = 0; p < 8; ++p) {
                const uint8_t * lptr = ql + (p >> 1) * 16;
                const int lsh = (p & 1) * 4;
                uint8_t u[16];
                for (int i = 0; i < 16; ++i) {
                    u[i] = (uint8_t) (((lptr[i] >> lsh) & 0x0Fu) | (((qh[i] >> p) & 1u) << 4));
                }
                sumi += td_scalar_dot16_htwist(u, 31, (tw32 >> (4*p)) & 15u, yq + 16*p, yt + 16*p);
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_td_h3_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_h3    * GGML_RESTRICT x = (const block_td_h3    *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    TD_AVX512_HTWIST_VEC_DOT_LOOP(TD_DOT512_H3);
#elif defined(__AVX2__)
    TD_AVX2_HTWIST_VEC_DOT_LOOP(3, TD_UNPACK256_H3);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t m4 = vdupq_n_u8(4);
    const int8x16_t vmo = vdupq_n_s8(7);
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * ql = x[ib].qs + grp*32;
            const uint8_t * qh = x[ib].qs + 64 + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            const uint8x16_t hraw = vld1q_u8(qh);
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);

            const uint8x16_t l0 = vld1q_u8(ql + 0);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l0, m3),                vandq_u8(vshlq_n_u8(hraw, 2), m4)), vmo, (tw32 >>  0) & 15u, yq +   0, yt +   0, &acc0);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(vshrq_n_u8(l0, 2), m3), vandq_u8(vshlq_n_u8(hraw, 1), m4)), vmo, (tw32 >>  4) & 15u, yq +  16, yt +  16, &acc1);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(vshrq_n_u8(l0, 4), m3), vandq_u8(hraw,                m4)), vmo, (tw32 >>  8) & 15u, yq +  32, yt +  32, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l0, 6),               vandq_u8(vshrq_n_u8(hraw, 1), m4)), vmo, (tw32 >> 12) & 15u, yq +  48, yt +  48, &acc1);

            const uint8x16_t l1 = vld1q_u8(ql + 16);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(l1, m3),                vandq_u8(vshrq_n_u8(hraw, 2), m4)), vmo, (tw32 >> 16) & 15u, yq +  64, yt +  64, &acc0);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(vshrq_n_u8(l1, 2), m3), vandq_u8(vshrq_n_u8(hraw, 3), m4)), vmo, (tw32 >> 20) & 15u, yq +  80, yt +  80, &acc1);
            td_neon_dot_stripe(vorrq_u8(vandq_u8(vshrq_n_u8(l1, 4), m3), vandq_u8(vshrq_n_u8(hraw, 4), m4)), vmo, (tw32 >> 24) & 15u, yq +  96, yt +  96, &acc0);
            td_neon_dot_stripe(vorrq_u8(vshrq_n_u8(l1, 6),               vandq_u8(vshrq_n_u8(hraw, 5), m4)), vmo, (tw32 >> 28) & 15u, yq + 112, yt + 112, &acc1);

            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * ql = x[ib].qs + grp*32;
            const uint8_t * qh = x[ib].qs + 64 + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32_t sumi = 0;
            for (int p = 0; p < 8; ++p) {
                const uint8_t * lptr = ql + (p >> 2) * 16;
                const int lsh = (p & 3) * 2;
                uint8_t u[16];
                for (int i = 0; i < 16; ++i) {
                    u[i] = (uint8_t) (((lptr[i] >> lsh) & 3u) | (((qh[i] >> p) & 1u) << 2));
                }
                sumi += td_scalar_dot16_htwist(u, 7, (tw32 >> (4*p)) & 15u, yq + 16*p, yt + 16*p);
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_td_h2_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_h2    * GGML_RESTRICT x = (const block_td_h2    *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    TD_AVX512_HTWIST_VEC_DOT_LOOP(TD_DOT512_H2);
#elif defined(__AVX2__)
    TD_AVX2_HTWIST_VEC_DOT_LOOP(2, TD_UNPACK256_H2);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t vmo = vdupq_n_s8(3);
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*32;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            for (int q = 0; q < 2; ++q) {
                const uint8x16_t raw = vld1q_u8(qs + q*16);
                const uint32_t tw16 = (tw32 >> (q * 16)) & 0xFFFFu;
                td_neon_dot_stripe(vandq_u8(raw, m3),                vmo, (tw16 >>  0) & 15u, yq + q*64 +  0, yt + q*64 +  0, &acc0);
                td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 2), m3), vmo, (tw16 >>  4) & 15u, yq + q*64 + 16, yt + q*64 + 16, &acc1);
                td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 4), m3), vmo, (tw16 >>  8) & 15u, yq + q*64 + 32, yt + q*64 + 32, &acc0);
                td_neon_dot_stripe(vshrq_n_u8(raw, 6),               vmo, (tw16 >> 12) & 15u, yq + q*64 + 48, yt + q*64 + 48, &acc1);
            }
            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*32;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32_t sumi = 0;
            for (int q = 0; q < 2; ++q) {
                const uint8_t * qptr = qs + q*16;
                for (int p = 0; p < 4; ++p) {
                    uint8_t u[16];
                    for (int i = 0; i < 16; ++i) u[i] = (uint8_t) ((qptr[i] >> (2*p)) & 3u);
                    sumi += td_scalar_dot16_htwist(u, 3, (tw32 >> (q*16 + 4*p)) & 15u, yq + q*64 + 16*p, yt + q*64 + 16*p);
                }
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_td_h1_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_h1    * GGML_RESTRICT x = (const block_td_h1    *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    TD_AVX512_HTWIST_VEC_DOT_LOOP(TD_DOT512_H1);
#elif defined(__AVX2__)
    TD_AVX2_HTWIST_VEC_DOT_LOOP(1, TD_UNPACK256_H1);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int8x16_t vmo = vdupq_n_s8(1);
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            const uint8x16_t raw = vld1q_u8(qs);
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            td_neon_dot_stripe(vandq_u8(raw, m1),                vmo, (tw32 >>  0) & 15u, yq +   0, yt +   0, &acc0);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 1), m1), vmo, (tw32 >>  4) & 15u, yq +  16, yt +  16, &acc1);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 2), m1), vmo, (tw32 >>  8) & 15u, yq +  32, yt +  32, &acc0);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 3), m1), vmo, (tw32 >> 12) & 15u, yq +  48, yt +  48, &acc1);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 4), m1), vmo, (tw32 >> 16) & 15u, yq +  64, yt +  64, &acc0);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 5), m1), vmo, (tw32 >> 20) & 15u, yq +  80, yt +  80, &acc1);
            td_neon_dot_stripe(vandq_u8(vshrq_n_u8(raw, 6), m1), vmo, (tw32 >> 24) & 15u, yq +  96, yt +  96, &acc0);
            td_neon_dot_stripe(vshrq_n_u8(raw, 7),               vmo, (tw32 >> 28) & 15u, yq + 112, yt + 112, &acc1);
            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t tw = td_load_tw64(x[ib].tw);
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*16;
            const int8_t  * yq = y[ib].qs + grp*128;
            const int8_t  * yt = y[ib].qt + grp*128;
            const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
            int32_t sumi = 0;
            for (int p = 0; p < 8; ++p) {
                uint8_t u[16];
                for (int i = 0; i < 16; ++i) u[i] = (uint8_t) ((qs[i] >> p) & 1u);
                sumi += td_scalar_dot16_htwist(u, 1, (tw32 >> (4*p)) & 15u, yq + 16*p, yt + 16*p);
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

// ============================================================================
// Polytope vec_dot Kernels: Twindragon-24 (F24-6) & Twindragon-600 (F600-8)
// ============================================================================

void ggml_vec_dot_td_f24_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_f24   * GGML_RESTRICT x = (const block_td_f24   *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512)
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i ones_16 = _mm512_set1_epi16(1);
#if defined(TD_HAVE_AVX512_VBMI)
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const td_avx512_f24_consts f24c = td_make_avx512_f24_consts();
    (void) zero;
#endif
    __m128 vsumf = _mm_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        __m512i wa[4], wb[4];
#if defined(TD_HAVE_AVX512_VBMI)
        td_avx512_decode_f24_block_u8(x[ib + 0].qs, &f24c, wa);
        td_avx512_decode_f24_block_u8(x[ib + 1].qs, &f24c, wb);
        const __m512i s0 = td_avx512_sum128_s8(y[ib + 0].qs +   0, ones_u8, ones_16);
        const __m512i s1 = td_avx512_sum128_s8(y[ib + 0].qs + 128, ones_u8, ones_16);
        const __m512i s2 = td_avx512_sum128_s8(y[ib + 1].qs +   0, ones_u8, ones_16);
        const __m512i s3 = td_avx512_sum128_s8(y[ib + 1].qs + 128, ones_u8, ones_16);
        const __m512i c0 = _mm512_sub_epi32(td_avx512_dot128_u8(wa[0], wa[1], y[ib + 0].qs +   0, ones_16), _mm512_add_epi32(s0, s0));
        const __m512i c1 = _mm512_sub_epi32(td_avx512_dot128_u8(wa[2], wa[3], y[ib + 0].qs + 128, ones_16), _mm512_add_epi32(s1, s1));
        const __m512i c2 = _mm512_sub_epi32(td_avx512_dot128_u8(wb[0], wb[1], y[ib + 1].qs +   0, ones_16), _mm512_add_epi32(s2, s2));
        const __m512i c3 = _mm512_sub_epi32(td_avx512_dot128_u8(wb[2], wb[3], y[ib + 1].qs + 128, ones_16), _mm512_add_epi32(s3, s3));
#else
        wa[0] = td_avx512_load_f24_64_s8(x[ib + 0].qs +  0);
        wa[1] = td_avx512_load_f24_64_s8(x[ib + 0].qs + 12);
        wa[2] = td_avx512_load_f24_64_s8(x[ib + 0].qs + 24);
        wa[3] = td_avx512_load_f24_64_s8(x[ib + 0].qs + 36);
        wb[0] = td_avx512_load_f24_64_s8(x[ib + 1].qs +  0);
        wb[1] = td_avx512_load_f24_64_s8(x[ib + 1].qs + 12);
        wb[2] = td_avx512_load_f24_64_s8(x[ib + 1].qs + 24);
        wb[3] = td_avx512_load_f24_64_s8(x[ib + 1].qs + 36);
        const __m512i c0 = td_avx512_dot128_s8_signed(wa[0], wa[1], y[ib + 0].qs +   0, zero, ones_16);
        const __m512i c1 = td_avx512_dot128_s8_signed(wa[2], wa[3], y[ib + 0].qs + 128, zero, ones_16);
        const __m512i c2 = td_avx512_dot128_s8_signed(wb[0], wb[1], y[ib + 1].qs +   0, zero, ones_16);
        const __m512i c3 = td_avx512_dot128_s8_signed(wb[2], wb[3], y[ib + 1].qs + 128, zero, ones_16);
#endif
        const __m128i dots = td_hsum4_512(c0, c1, c2, c3);
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d);
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]);
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf);
    }
    sumf = td_hsum128_ps(vsumf);
    if (ib < nb) {
        __m512i w[4];
#if defined(TD_HAVE_AVX512_VBMI)
        td_avx512_decode_f24_block_u8(x[ib].qs, &f24c, w);
        const __m512i ys0 = td_avx512_sum128_s8(y[ib].qs +   0, ones_u8, ones_16);
        const __m512i ys1 = td_avx512_sum128_s8(y[ib].qs + 128, ones_u8, ones_16);
        const __m512i c0 = _mm512_sub_epi32(td_avx512_dot128_u8(w[0], w[1], y[ib].qs +   0, ones_16), _mm512_add_epi32(ys0, ys0));
        const __m512i c1 = _mm512_sub_epi32(td_avx512_dot128_u8(w[2], w[3], y[ib].qs + 128, ones_16), _mm512_add_epi32(ys1, ys1));
#else
        w[0] = td_avx512_load_f24_64_s8(x[ib].qs +  0);
        w[1] = td_avx512_load_f24_64_s8(x[ib].qs + 12);
        w[2] = td_avx512_load_f24_64_s8(x[ib].qs + 24);
        w[3] = td_avx512_load_f24_64_s8(x[ib].qs + 36);
        const __m512i c0 = td_avx512_dot128_s8_signed(w[0], w[1], y[ib].qs +   0, zero, ones_16);
        const __m512i c1 = td_avx512_dot128_s8_signed(w[2], w[3], y[ib].qs + 128, zero, ones_16);
#endif
        int32_t s0, s1;
        td_hsum2_512(c0, c1, &s0, &s1);
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0;
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1;
    }
#elif defined(__AVX2__)
    const __m256i ones_16 = _mm256_set1_epi16(1);
    __m128 vsumf = _mm_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        __m256i w[4];
        w[0] = td_avx2_load_f24_32_s8(x[ib + 0].qs +  0); w[1] = td_avx2_load_f24_32_s8(x[ib + 0].qs +  6);
        w[2] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 12); w[3] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 18);
        const __m256i c0 = td_avx2_dot128_s8_signed(w, y[ib + 0].qs +   0, ones_16);
        w[0] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 24); w[1] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 30);
        w[2] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 36); w[3] = td_avx2_load_f24_32_s8(x[ib + 0].qs + 42);
        const __m256i c1 = td_avx2_dot128_s8_signed(w, y[ib + 0].qs + 128, ones_16);
        w[0] = td_avx2_load_f24_32_s8(x[ib + 1].qs +  0); w[1] = td_avx2_load_f24_32_s8(x[ib + 1].qs +  6);
        w[2] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 12); w[3] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 18);
        const __m256i c2 = td_avx2_dot128_s8_signed(w, y[ib + 1].qs +   0, ones_16);
        w[0] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 24); w[1] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 30);
        w[2] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 36); w[3] = td_avx2_load_f24_32_s8(x[ib + 1].qs + 42);
        const __m256i c3 = td_avx2_dot128_s8_signed(w, y[ib + 1].qs + 128, ones_16);
        const __m128i dots = td_hsum4_256(c0, c1, c2, c3);
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d);
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]);
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf);
    }
    sumf = td_hsum128_ps(vsumf);
    if (ib < nb) {
        __m256i w[4];
        w[0] = td_avx2_load_f24_32_s8(x[ib].qs +  0); w[1] = td_avx2_load_f24_32_s8(x[ib].qs +  6);
        w[2] = td_avx2_load_f24_32_s8(x[ib].qs + 12); w[3] = td_avx2_load_f24_32_s8(x[ib].qs + 18);
        const __m256i c0 = td_avx2_dot128_s8_signed(w, y[ib].qs +   0, ones_16);
        w[0] = td_avx2_load_f24_32_s8(x[ib].qs + 24); w[1] = td_avx2_load_f24_32_s8(x[ib].qs + 30);
        w[2] = td_avx2_load_f24_32_s8(x[ib].qs + 36); w[3] = td_avx2_load_f24_32_s8(x[ib].qs + 42);
        const __m256i c1 = td_avx2_dot128_s8_signed(w, y[ib].qs + 128, ones_16);
        int32_t s0, s1;
        td_hsum2_256(c0, c1, &s0, &s1);
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0;
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1;
    }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int ib = 0; ib < nb; ++ib) {
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*24;
            const int8_t  * yq = y[ib].qs + grp*128;
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            for (int g = 0; g < 8; g += 2) {
                const uint32_t p0 =  (uint32_t) qs[3*g + 0]
                                  | ((uint32_t) qs[3*g + 1] << 8)
                                  | ((uint32_t) qs[3*g + 2] << 16);
                const uint32_t w0[4] = {
                    td_f24_lut[ p0        & 63u],
                    td_f24_lut[(p0 >>  6) & 63u],
                    td_f24_lut[(p0 >> 12) & 63u],
                    td_f24_lut[(p0 >> 18) & 63u],
                };
                acc0 = vdotq_s32(acc0, vreinterpretq_s8_u32(vld1q_u32(w0)), vld1q_s8(yq + g*16));

                const uint32_t p1 =  (uint32_t) qs[3*(g+1) + 0]
                                  | ((uint32_t) qs[3*(g+1) + 1] << 8)
                                  | ((uint32_t) qs[3*(g+1) + 2] << 16);
                const uint32_t w1[4] = {
                    td_f24_lut[ p1        & 63u],
                    td_f24_lut[(p1 >>  6) & 63u],
                    td_f24_lut[(p1 >> 12) & 63u],
                    td_f24_lut[(p1 >> 18) & 63u],
                };
                acc1 = vdotq_s32(acc1, vreinterpretq_s8_u32(vld1q_u32(w1)), vld1q_s8(yq + (g+1)*16));
            }
            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*24;
            const int8_t  * yq = y[ib].qs + grp*128;
            int32_t sumi = 0;
            for (int g = 0; g < 8; ++g) {
                const uint32_t p =  (uint32_t) qs[3*g + 0]
                                 | ((uint32_t) qs[3*g + 1] << 8)
                                 | ((uint32_t) qs[3*g + 2] << 16);
                uint32_t w4[4] = {
                    td_f24_lut[ p        & 63u],
                    td_f24_lut[(p >>  6) & 63u],
                    td_f24_lut[(p >> 12) & 63u],
                    td_f24_lut[(p >> 18) & 63u],
                };
                const int8_t * wb = (const int8_t *) w4;
                for (int i = 0; i < 16; ++i) sumi += (int32_t) wb[i] * (int32_t) yq[g*16 + i];
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_td_f600_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);
    const int nb = n / QK_TD;
    const block_td_f600  * GGML_RESTRICT x = (const block_td_f600  *) vx;
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;

    float sumf = 0.0f;
#if defined(TD_HAVE_AVX512_VNNI)
    __m128 vsumf = _mm_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m256i c0 = td_vl_dot128_f600(x[ib + 0].qs +  0, y[ib + 0].qs +   0);
        const __m256i c1 = td_vl_dot128_f600(x[ib + 0].qs + 32, y[ib + 0].qs + 128);
        const __m256i c2 = td_vl_dot128_f600(x[ib + 1].qs +  0, y[ib + 1].qs +   0);
        const __m256i c3 = td_vl_dot128_f600(x[ib + 1].qs + 32, y[ib + 1].qs + 128);
        const __m128i dots = td_vl_hsum4_256(c0, c1, c2, c3);
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d);
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]);
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf);
    }
    sumf = td_hsum128_ps(vsumf);
    if (ib < nb) {
        const __m256i c0 = td_vl_dot128_f600(x[ib].qs +  0, y[ib].qs +   0);
        const __m256i c1 = td_vl_dot128_f600(x[ib].qs + 32, y[ib].qs + 128);
        int32_t s0, s1;
        td_vl_hsum2_256(c0, c1, &s0, &s1);
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0;
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1;
    }
#elif defined(TD_HAVE_AVX512)
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i ones_16 = _mm512_set1_epi16(1);
    __m128 vsumf = _mm_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m512i c0 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib + 0].qs +  0),
            td_avx512_load_f600_64_s8(x[ib + 0].qs + 16),
            y[ib + 0].qs +   0, zero, ones_16);
        const __m512i c1 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib + 0].qs + 32),
            td_avx512_load_f600_64_s8(x[ib + 0].qs + 48),
            y[ib + 0].qs + 128, zero, ones_16);
        const __m512i c2 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib + 1].qs +  0),
            td_avx512_load_f600_64_s8(x[ib + 1].qs + 16),
            y[ib + 1].qs +   0, zero, ones_16);
        const __m512i c3 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib + 1].qs + 32),
            td_avx512_load_f600_64_s8(x[ib + 1].qs + 48),
            y[ib + 1].qs + 128, zero, ones_16);
        const __m128i dots = td_hsum4_512(c0, c1, c2, c3);
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d);
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]);
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf);
    }
    sumf = td_hsum128_ps(vsumf);
    if (ib < nb) {
        const __m512i c0 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib].qs +  0),
            td_avx512_load_f600_64_s8(x[ib].qs + 16),
            y[ib].qs +   0, zero, ones_16);
        const __m512i c1 = td_avx512_dot128_s8_signed(
            td_avx512_load_f600_64_s8(x[ib].qs + 32),
            td_avx512_load_f600_64_s8(x[ib].qs + 48),
            y[ib].qs + 128, zero, ones_16);
        int32_t s0, s1;
        td_hsum2_512(c0, c1, &s0, &s1);
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0;
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1;
    }
#elif defined(__AVX2__)
    const __m256i ones_16 = _mm256_set1_epi16(1);
    __m128 vsumf = _mm_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        __m256i w[4];
        w[0] = td_avx2_load_f600_32_s8(x[ib + 0].qs +  0); w[1] = td_avx2_load_f600_32_s8(x[ib + 0].qs +  8);
        w[2] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 16); w[3] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 24);
        const __m256i c0 = td_avx2_dot128_s8_signed(w, y[ib + 0].qs +   0, ones_16);
        w[0] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 32); w[1] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 40);
        w[2] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 48); w[3] = td_avx2_load_f600_32_s8(x[ib + 0].qs + 56);
        const __m256i c1 = td_avx2_dot128_s8_signed(w, y[ib + 0].qs + 128, ones_16);
        w[0] = td_avx2_load_f600_32_s8(x[ib + 1].qs +  0); w[1] = td_avx2_load_f600_32_s8(x[ib + 1].qs +  8);
        w[2] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 16); w[3] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 24);
        const __m256i c2 = td_avx2_dot128_s8_signed(w, y[ib + 1].qs +   0, ones_16);
        w[0] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 32); w[1] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 40);
        w[2] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 48); w[3] = td_avx2_load_f600_32_s8(x[ib + 1].qs + 56);
        const __m256i c3 = td_avx2_dot128_s8_signed(w, y[ib + 1].qs + 128, ones_16);
        const __m128i dots = td_hsum4_256(c0, c1, c2, c3);
        const __m128  vdx  = td_cvt4_fp16_ps(x[ib].d, x[ib + 1].d);
        const __m128  vdy  = _mm_set_ps(y[ib + 1].d[1], y[ib + 1].d[0], y[ib].d[1], y[ib].d[0]);
        vsumf = _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), vsumf);
    }
    sumf = td_hsum128_ps(vsumf);
    if (ib < nb) {
        __m256i w[4];
        w[0] = td_avx2_load_f600_32_s8(x[ib].qs +  0); w[1] = td_avx2_load_f600_32_s8(x[ib].qs +  8);
        w[2] = td_avx2_load_f600_32_s8(x[ib].qs + 16); w[3] = td_avx2_load_f600_32_s8(x[ib].qs + 24);
        const __m256i c0 = td_avx2_dot128_s8_signed(w, y[ib].qs +   0, ones_16);
        w[0] = td_avx2_load_f600_32_s8(x[ib].qs + 32); w[1] = td_avx2_load_f600_32_s8(x[ib].qs + 40);
        w[2] = td_avx2_load_f600_32_s8(x[ib].qs + 48); w[3] = td_avx2_load_f600_32_s8(x[ib].qs + 56);
        const __m256i c1 = td_avx2_dot128_s8_signed(w, y[ib].qs + 128, ones_16);
        int32_t s0, s1;
        td_hsum2_256(c0, c1, &s0, &s1);
        sumf += td_fp16_to_fp32(x[ib].d[0]) * y[ib].d[0] * (float) s0;
        sumf += td_fp16_to_fp32(x[ib].d[1]) * y[ib].d[1] * (float) s1;
    }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int ib = 0; ib < nb; ++ib) {
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*32;
            const int8_t  * yq = y[ib].qs + grp*128;
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            for (int g = 0; g < 8; g += 2) {
                const uint32_t w0[4] = {
                    td_f600_lut[qs[4*g + 0]],
                    td_f600_lut[qs[4*g + 1]],
                    td_f600_lut[qs[4*g + 2]],
                    td_f600_lut[qs[4*g + 3]],
                };
                acc0 = vdotq_s32(acc0, vreinterpretq_s8_u32(vld1q_u32(w0)), vld1q_s8(yq + g*16));

                const uint32_t w1[4] = {
                    td_f600_lut[qs[4*(g+1) + 0]],
                    td_f600_lut[qs[4*(g+1) + 1]],
                    td_f600_lut[qs[4*(g+1) + 2]],
                    td_f600_lut[qs[4*(g+1) + 3]],
                };
                acc1 = vdotq_s32(acc1, vreinterpretq_s8_u32(vld1q_u32(w1)), vld1q_s8(yq + (g+1)*16));
            }
            const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        for (int grp = 0; grp < 2; ++grp) {
            const uint8_t * qs = x[ib].qs + grp*32;
            const int8_t  * yq = y[ib].qs + grp*128;
            int32_t sumi = 0;
            for (int g = 0; g < 8; ++g) {
                uint32_t w4[4] = {
                    td_f600_lut[qs[4*g + 0]],
                    td_f600_lut[qs[4*g + 1]],
                    td_f600_lut[qs[4*g + 2]],
                    td_f600_lut[qs[4*g + 3]],
                };
                const int8_t * wb = (const int8_t *) w4;
                for (int i = 0; i < 16; ++i) sumi += (int32_t) wb[i] * (int32_t) yq[g*16 + i];
            }
            sumf += td_fp16_to_fp32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;
        }
    }
#endif
    *s = sumf;
}

// ============================================================================
// Shared Decode-Once-Per-Batch Prefill Tile Kernel (AVX-512 / AVX2 / NEON / Scalar)
// ============================================================================

#define TD_BATCH_MAX_TOK  16
#define TD_HTWIST_IB_TILE 2
#define TD_POLY_IB_TILE   8

#if defined(TD_HAVE_AVX512)

// Interleaves 8 tokens across aq0/kn0/k0 then aq1/kn1/k1 using dword twist blend (vpblendmd).
static inline void td_avx512_batch_htwist_group(
        __m512i aq0, __m512i aq1, __mmask64 kn0, __mmask64 kn1,
        __mmask16 k0, __mmask16 k1,
        float dx, int ib, int grp, int n_tokens,
        const block_q8_rht64 * const * ys,
        const td_avx512_consts * c,
        float * sumf) {
    const int goff = grp * 128;
    const __m128 vdx = _mm_set1_ps(dx);
    const __m512i zero = c->zero;
    int t = 0;
#if defined(TD_HAVE_AVX512_VNNI)
    for (; t + 7 < n_tokens; t += 8) {
        const __m512i x00 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 0][ib].qs + goff, ys[t + 0][ib].qt + goff, k0), kn0, zero);
        const __m512i x10 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 1][ib].qs + goff, ys[t + 1][ib].qt + goff, k0), kn0, zero);
        const __m512i x20 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 2][ib].qs + goff, ys[t + 2][ib].qt + goff, k0), kn0, zero);
        const __m512i x30 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 3][ib].qs + goff, ys[t + 3][ib].qt + goff, k0), kn0, zero);
        const __m512i x40 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 4][ib].qs + goff, ys[t + 4][ib].qt + goff, k0), kn0, zero);
        const __m512i x50 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 5][ib].qs + goff, ys[t + 5][ib].qt + goff, k0), kn0, zero);
        const __m512i x60 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 6][ib].qs + goff, ys[t + 6][ib].qt + goff, k0), kn0, zero);
        const __m512i x70 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 7][ib].qs + goff, ys[t + 7][ib].qt + goff, k0), kn0, zero);

        __m512i a0 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x00);
        __m512i a1 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x10);
        __m512i a2 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x20);
        __m512i a3 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x30);
        __m512i a4 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x40);
        __m512i a5 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x50);
        __m512i a6 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x60);
        __m512i a7 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0, x70);

        const __m512i x01 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 0][ib].qs + goff + 64, ys[t + 0][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x11 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 1][ib].qs + goff + 64, ys[t + 1][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x21 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 2][ib].qs + goff + 64, ys[t + 2][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x31 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 3][ib].qs + goff + 64, ys[t + 3][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x41 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 4][ib].qs + goff + 64, ys[t + 4][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x51 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 5][ib].qs + goff + 64, ys[t + 5][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x61 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 6][ib].qs + goff + 64, ys[t + 6][ib].qt + goff + 64, k1), kn1, zero);
        const __m512i x71 = td_avx512_mask_sub_inplace(td_avx512_load_twist(ys[t + 7][ib].qs + goff + 64, ys[t + 7][ib].qt + goff + 64, k1), kn1, zero);

        a0 = _mm512_dpbusd_epi32(a0, aq1, x01);
        a1 = _mm512_dpbusd_epi32(a1, aq1, x11);
        a2 = _mm512_dpbusd_epi32(a2, aq1, x21);
        a3 = _mm512_dpbusd_epi32(a3, aq1, x31);
        a4 = _mm512_dpbusd_epi32(a4, aq1, x41);
        a5 = _mm512_dpbusd_epi32(a5, aq1, x51);
        a6 = _mm512_dpbusd_epi32(a6, aq1, x61);
        a7 = _mm512_dpbusd_epi32(a7, aq1, x71);

        const __m128i d0 = td_hsum4_512(a0, a1, a2, a3);
        const __m128i d1 = td_hsum4_512(a4, a5, a6, a7);
        const __m128 dy0 = _mm_set_ps(ys[t + 3][ib].d[grp], ys[t + 2][ib].d[grp], ys[t + 1][ib].d[grp], ys[t + 0][ib].d[grp]);
        const __m128 dy1 = _mm_set_ps(ys[t + 7][ib].d[grp], ys[t + 6][ib].d[grp], ys[t + 5][ib].d[grp], ys[t + 4][ib].d[grp]);
        _mm_storeu_ps(sumf + t + 0, _mm_fmadd_ps(_mm_mul_ps(vdx, dy0), _mm_cvtepi32_ps(d0), _mm_loadu_ps(sumf + t + 0)));
        _mm_storeu_ps(sumf + t + 4, _mm_fmadd_ps(_mm_mul_ps(vdx, dy1), _mm_cvtepi32_ps(d1), _mm_loadu_ps(sumf + t + 4)));
    }
#endif
    for (; t + 3 < n_tokens; t += 4) {
        const block_q8_rht64 * y0 = &ys[t + 0][ib];
        const block_q8_rht64 * y1 = &ys[t + 1][ib];
        const block_q8_rht64 * y2 = &ys[t + 2][ib];
        const block_q8_rht64 * y3 = &ys[t + 3][ib];
        const __m512i a0 = td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1,
            td_avx512_load_twist(y0->qs + goff, y0->qt + goff, k0), td_avx512_load_twist(y0->qs + goff + 64, y0->qt + goff + 64, k1), zero, c->ones_16);
        const __m512i a1 = td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1,
            td_avx512_load_twist(y1->qs + goff, y1->qt + goff, k0), td_avx512_load_twist(y1->qs + goff + 64, y1->qt + goff + 64, k1), zero, c->ones_16);
        const __m512i a2 = td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1,
            td_avx512_load_twist(y2->qs + goff, y2->qt + goff, k0), td_avx512_load_twist(y2->qs + goff + 64, y2->qt + goff + 64, k1), zero, c->ones_16);
        const __m512i a3 = td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1,
            td_avx512_load_twist(y3->qs + goff, y3->qt + goff, k0), td_avx512_load_twist(y3->qs + goff + 64, y3->qt + goff + 64, k1), zero, c->ones_16);
        const __m128i dots = td_hsum4_512(a0, a1, a2, a3);
        const __m128  vdy  = _mm_set_ps(y3->d[grp], y2->d[grp], y1->d[grp], y0->d[grp]);
        _mm_storeu_ps(sumf + t, _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), _mm_loadu_ps(sumf + t)));
    }
    for (; t < n_tokens; ++t) {
        const block_q8_rht64 * yt = &ys[t][ib];
        const __m512i a = td_avx512_dot128_signed_pair(aq0, aq1, kn0, kn1,
            td_avx512_load_twist(yt->qs + goff, yt->qt + goff, k0), td_avx512_load_twist(yt->qs + goff + 64, yt->qt + goff + 64, k1), zero, c->ones_16);
        sumf[t] += dx * yt->d[grp] * (float) td_hsum512_epi32(a);
    }
}

#if defined(TD_HAVE_AVX512_VNNI)
// 2-row x 4-token register-blocked group dot: loads each token's qs/qt once and reuses across 2 weight rows.
static inline void td_avx512_batch_htwist_group_2rows(
        __m512i aq0_a, __m512i aq1_a, __mmask64 kn0_a, __mmask64 kn1_a, __mmask16 k0_a, __mmask16 k1_a, float dx_a,
        __m512i aq0_b, __m512i aq1_b, __mmask64 kn0_b, __mmask64 kn1_b, __mmask16 k0_b, __mmask16 k1_b, float dx_b,
        int ib, int grp, int n_tokens,
        const block_q8_rht64 * const * ys,
        const td_avx512_consts * c,
        float * sumf_a, float * sumf_b) {
    const int goff = grp * 128;
    const __m128 vdx_a = _mm_set1_ps(dx_a);
    const __m128 vdx_b = _mm_set1_ps(dx_b);
    const __m512i zero = c->zero;
    int t = 0;
    for (; t + 3 < n_tokens; t += 4) {
        const block_q8_rht64 * y0 = &ys[t + 0][ib];
        const block_q8_rht64 * y1 = &ys[t + 1][ib];
        const block_q8_rht64 * y2 = &ys[t + 2][ib];
        const block_q8_rht64 * y3 = &ys[t + 3][ib];

        const __m512i vq0 = _mm512_loadu_si512((const void *) (y0->qs + goff));
        const __m512i vt0 = _mm512_loadu_si512((const void *) (y0->qt + goff));
        __m512i a0 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_a, vq0, vt0), kn0_a, zero));
        __m512i b0 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_b, vq0, vt0), kn0_b, zero));

        const __m512i vq1 = _mm512_loadu_si512((const void *) (y1->qs + goff));
        const __m512i vt1 = _mm512_loadu_si512((const void *) (y1->qt + goff));
        __m512i a1 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_a, vq1, vt1), kn0_a, zero));
        __m512i b1 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_b, vq1, vt1), kn0_b, zero));

        const __m512i vq2 = _mm512_loadu_si512((const void *) (y2->qs + goff));
        const __m512i vt2 = _mm512_loadu_si512((const void *) (y2->qt + goff));
        __m512i a2 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_a, vq2, vt2), kn0_a, zero));
        __m512i b2 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_b, vq2, vt2), kn0_b, zero));

        const __m512i vq3 = _mm512_loadu_si512((const void *) (y3->qs + goff));
        const __m512i vt3 = _mm512_loadu_si512((const void *) (y3->qt + goff));
        __m512i a3 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_a, vq3, vt3), kn0_a, zero));
        __m512i b3 = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_b, vq3, vt3), kn0_b, zero));

        const __m512i uq0 = _mm512_loadu_si512((const void *) (y0->qs + goff + 64));
        const __m512i ut0 = _mm512_loadu_si512((const void *) (y0->qt + goff + 64));
        a0 = _mm512_dpbusd_epi32(a0, aq1_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_a, uq0, ut0), kn1_a, zero));
        b0 = _mm512_dpbusd_epi32(b0, aq1_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_b, uq0, ut0), kn1_b, zero));

        const __m512i uq1 = _mm512_loadu_si512((const void *) (y1->qs + goff + 64));
        const __m512i ut1 = _mm512_loadu_si512((const void *) (y1->qt + goff + 64));
        a1 = _mm512_dpbusd_epi32(a1, aq1_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_a, uq1, ut1), kn1_a, zero));
        b1 = _mm512_dpbusd_epi32(b1, aq1_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_b, uq1, ut1), kn1_b, zero));

        const __m512i uq2 = _mm512_loadu_si512((const void *) (y2->qs + goff + 64));
        const __m512i ut2 = _mm512_loadu_si512((const void *) (y2->qt + goff + 64));
        a2 = _mm512_dpbusd_epi32(a2, aq1_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_a, uq2, ut2), kn1_a, zero));
        b2 = _mm512_dpbusd_epi32(b2, aq1_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_b, uq2, ut2), kn1_b, zero));

        const __m512i uq3 = _mm512_loadu_si512((const void *) (y3->qs + goff + 64));
        const __m512i ut3 = _mm512_loadu_si512((const void *) (y3->qt + goff + 64));
        a3 = _mm512_dpbusd_epi32(a3, aq1_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_a, uq3, ut3), kn1_a, zero));
        b3 = _mm512_dpbusd_epi32(b3, aq1_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_b, uq3, ut3), kn1_b, zero));

        const __m128i da = td_hsum4_512(a0, a1, a2, a3);
        const __m128i db = td_hsum4_512(b0, b1, b2, b3);
        const __m128 vdy = _mm_set_ps(y3->d[grp], y2->d[grp], y1->d[grp], y0->d[grp]);
        _mm_storeu_ps(sumf_a + t, _mm_fmadd_ps(_mm_mul_ps(vdx_a, vdy), _mm_cvtepi32_ps(da), _mm_loadu_ps(sumf_a + t)));
        _mm_storeu_ps(sumf_b + t, _mm_fmadd_ps(_mm_mul_ps(vdx_b, vdy), _mm_cvtepi32_ps(db), _mm_loadu_ps(sumf_b + t)));
    }
    for (; t < n_tokens; ++t) {
        const block_q8_rht64 * yt = &ys[t][ib];
        const __m512i vq = _mm512_loadu_si512((const void *) (yt->qs + goff));
        const __m512i vt = _mm512_loadu_si512((const void *) (yt->qt + goff));
        const __m512i uq = _mm512_loadu_si512((const void *) (yt->qs + goff + 64));
        const __m512i ut = _mm512_loadu_si512((const void *) (yt->qt + goff + 64));
        __m512i a = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_a, vq, vt), kn0_a, zero));
        __m512i b = _mm512_dpbusd_epi32(td_avx512_zero(), aq0_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k0_b, vq, vt), kn0_b, zero));
        a = _mm512_dpbusd_epi32(a, aq1_a, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_a, uq, ut), kn1_a, zero));
        b = _mm512_dpbusd_epi32(b, aq1_b, td_avx512_mask_sub_inplace(_mm512_mask_blend_epi32(k1_b, uq, ut), kn1_b, zero));
        const float dy = yt->d[grp];
        sumf_a[t] += dx_a * dy * (float) td_hsum512_epi32(a);
        sumf_b[t] += dx_b * dy * (float) td_hsum512_epi32(b);
    }
}
#endif

static void td_avx512_mul_mat_tile_htwist(
        int k_bits, int nb, int n_rows, int n_tokens,
        const char * vx, size_t row_stride_x,
        const block_q8_rht64 * const * ys,
        float * out, int out_stride) {
    const td_avx512_consts c = td_make_avx512_consts();
    const size_t blk_size = (k_bits == 1) ? sizeof(block_td_h1)
                          : (k_bits == 2) ? sizeof(block_td_h2)
                          : (k_bits == 3) ? sizeof(block_td_h3)
                          : (k_bits == 4) ? sizeof(block_td_h4)
                                          : sizeof(block_td_h5);
    const size_t qs_bytes = (size_t) k_bits * 32;

    for (int t = 0; t < n_tokens; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            out[t * out_stride + r] = 0.0f;
        }
    }

    // Tile K in 2-block slabs so 16 tokens * 2 blocks * 520 B = 16.6 KB stays in L1D across all rows.
    for (int ib0 = 0; ib0 < nb; ib0 += TD_HTWIST_IB_TILE) {
        const int ib_end = (ib0 + TD_HTWIST_IB_TILE < nb) ? (ib0 + TD_HTWIST_IB_TILE) : nb;
        int r = 0;
#if defined(TD_HAVE_AVX512_VNNI)
        for (; r + 1 < n_rows; r += 2) {
            float sumf_a[TD_BATCH_MAX_TOK];
            float sumf_b[TD_BATCH_MAX_TOK];
            for (int t = 0; t < n_tokens; ++t) {
                sumf_a[t] = out[t * out_stride + r + 0];
                sumf_b[t] = out[t * out_stride + r + 1];
            }
            const uint8_t * row_a = (const uint8_t *) (vx + (size_t) (r + 0) * row_stride_x);
            const uint8_t * row_b = (const uint8_t *) (vx + (size_t) (r + 1) * row_stride_x);

            for (int ib = ib0; ib < ib_end; ++ib) {
                const uint8_t * blk_a = row_a + (size_t) ib * blk_size;
                const uint8_t * blk_b = row_b + (size_t) ib * blk_size;
                ggml_half hd_a[2], hd_b[2];
                memcpy(hd_a, blk_a, sizeof(hd_a));
                memcpy(hd_b, blk_b, sizeof(hd_b));
                const uint8_t * qs_a = blk_a + sizeof(hd_a);
                const uint8_t * qs_b = blk_b + sizeof(hd_b);
                const uint8_t * tw_a = qs_a + qs_bytes;
                const uint8_t * tw_b = qs_b + qs_bytes;

                __m512i aq0_a, aq1_a, aq0_b, aq1_b;
                __mmask64 kn0_a, kn1_a, kn0_b, kn1_b;
                for (int grp = 0; grp < 2; ++grp) {
                    td_avx512_unpack_aq_kn_grp128(k_bits, qs_a, grp, &c, &aq0_a, &aq1_a, &kn0_a, &kn1_a);
                    td_avx512_unpack_aq_kn_grp128(k_bits, qs_b, grp, &c, &aq0_b, &aq1_b, &kn0_b, &kn1_b);
                    td_avx512_batch_htwist_group_2rows(
                        aq0_a, aq1_a, kn0_a, kn1_a, td_load_tw16(tw_a + grp * 4 + 0), td_load_tw16(tw_a + grp * 4 + 2), td_fp16_to_fp32(hd_a[grp]),
                        aq0_b, aq1_b, kn0_b, kn1_b, td_load_tw16(tw_b + grp * 4 + 0), td_load_tw16(tw_b + grp * 4 + 2), td_fp16_to_fp32(hd_b[grp]),
                        ib, grp, n_tokens, ys, &c, sumf_a, sumf_b);
                }
            }

            for (int t = 0; t < n_tokens; ++t) {
                out[t * out_stride + r + 0] = sumf_a[t];
                out[t * out_stride + r + 1] = sumf_b[t];
            }
        }
#endif
        for (; r < n_rows; ++r) {
            float sumf[TD_BATCH_MAX_TOK];
            for (int t = 0; t < n_tokens; ++t) {
                sumf[t] = out[t * out_stride + r];
            }
            const uint8_t * row_ptr = (const uint8_t *) (vx + (size_t) r * row_stride_x);

            for (int ib = ib0; ib < ib_end; ++ib) {
                const uint8_t * blk = row_ptr + (size_t) ib * blk_size;
                ggml_half hd[2];
                memcpy(hd, blk, sizeof(hd));
                const uint8_t * qs = blk + sizeof(hd);
                const uint8_t * tw = qs + qs_bytes;

                __m512i aq0, aq1;
                __mmask64 kn0, kn1;
                td_avx512_unpack_aq_kn_grp128(k_bits, qs, 0, &c, &aq0, &aq1, &kn0, &kn1);
                td_avx512_batch_htwist_group(aq0, aq1, kn0, kn1,
                    td_load_tw16(tw + 0), td_load_tw16(tw + 2),
                    td_fp16_to_fp32(hd[0]), ib, 0, n_tokens, ys, &c, sumf);

                td_avx512_unpack_aq_kn_grp128(k_bits, qs, 1, &c, &aq0, &aq1, &kn0, &kn1);
                td_avx512_batch_htwist_group(aq0, aq1, kn0, kn1,
                    td_load_tw16(tw + 4), td_load_tw16(tw + 6),
                    td_fp16_to_fp32(hd[1]), ib, 1, n_tokens, ys, &c, sumf);
            }

            for (int t = 0; t < n_tokens; ++t) {
                out[t * out_stride + r] = sumf[t];
            }
        }
    }
}

static void td_avx512_mul_mat_tile_polytope(
        bool is_f24, int nb, int n_rows, int n_tokens,
        const char * vx, size_t row_stride_x,
        const block_q8_rht64 * const * ys,
        float * out, int out_stride) {
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const __m512i ones_16 = _mm512_set1_epi16(1);
    const int32_t bias    = is_f24 ? 2 : 30;
    const __m512i bias_v  = _mm512_set1_epi8((char) bias);
    const size_t blk_size = is_f24 ? sizeof(block_td_f24) : sizeof(block_td_f600);
#if defined(TD_HAVE_AVX512_VBMI)
    const td_avx512_f24_consts f24c = td_make_avx512_f24_consts();
#endif

    for (int t = 0; t < n_tokens; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            out[t * out_stride + r] = 0.0f;
        }
    }

    int32_t bias_xsum[TD_POLY_IB_TILE * 2][TD_BATCH_MAX_TOK];

    for (int ib0 = 0; ib0 < nb; ib0 += TD_POLY_IB_TILE) {
        const int ib_cnt = (ib0 + TD_POLY_IB_TILE < nb) ? TD_POLY_IB_TILE : (nb - ib0);

        for (int di = 0; di < ib_cnt; ++di) {
            const int ib = ib0 + di;
            for (int grp = 0; grp < 2; ++grp) {
                const int goff = grp * 128;
                int t = 0;
                for (; t + 3 < n_tokens; t += 4) {
                    const __m512i s0 = td_avx512_sum128_s8(ys[t + 0][ib].qs + goff, ones_u8, ones_16);
                    const __m512i s1 = td_avx512_sum128_s8(ys[t + 1][ib].qs + goff, ones_u8, ones_16);
                    const __m512i s2 = td_avx512_sum128_s8(ys[t + 2][ib].qs + goff, ones_u8, ones_16);
                    const __m512i s3 = td_avx512_sum128_s8(ys[t + 3][ib].qs + goff, ones_u8, ones_16);
                    const __m128i v  = td_hsum4_512(s0, s1, s2, s3);
                    const __m128i vb = is_f24
                        ? _mm_slli_epi32(v, 1)
                        : _mm_sub_epi32(_mm_slli_epi32(v, 5), _mm_slli_epi32(v, 1));
                    _mm_storeu_si128((__m128i *) &bias_xsum[di * 2 + grp][t], vb);
                }
                for (; t < n_tokens; ++t) {
                    const int32_t sv = td_hsum512_epi32(td_avx512_sum128_s8(ys[t][ib].qs + goff, ones_u8, ones_16));
                    bias_xsum[di * 2 + grp][t] = bias * sv;
                }
            }
        }

        for (int r = 0; r < n_rows; ++r) {
            float sumf[TD_BATCH_MAX_TOK];
            for (int t = 0; t < n_tokens; ++t) {
                sumf[t] = out[t * out_stride + r];
            }
            const uint8_t * row_ptr = (const uint8_t *) (vx + (size_t) r * row_stride_x);

            for (int di = 0; di < ib_cnt; ++di) {
                const int ib = ib0 + di;
                const uint8_t * blk = row_ptr + (size_t) ib * blk_size;
                ggml_half hd[2];
                memcpy(hd, blk, sizeof(hd));
                const uint8_t * qs = blk + sizeof(hd);

                __m512i w[4];
                if (is_f24) {
#if defined(TD_HAVE_AVX512_VBMI)
                    td_avx512_decode_f24_block_u8(qs, &f24c, w);
#else
                    w[0] = _mm512_add_epi8(td_avx512_load_f24_64_s8(qs +  0), bias_v);
                    w[1] = _mm512_add_epi8(td_avx512_load_f24_64_s8(qs + 12), bias_v);
                    w[2] = _mm512_add_epi8(td_avx512_load_f24_64_s8(qs + 24), bias_v);
                    w[3] = _mm512_add_epi8(td_avx512_load_f24_64_s8(qs + 36), bias_v);
#endif
                } else {
                    w[0] = _mm512_add_epi8(td_avx512_load_f600_64_s8(qs +  0), bias_v);
                    w[1] = _mm512_add_epi8(td_avx512_load_f600_64_s8(qs + 16), bias_v);
                    w[2] = _mm512_add_epi8(td_avx512_load_f600_64_s8(qs + 32), bias_v);
                    w[3] = _mm512_add_epi8(td_avx512_load_f600_64_s8(qs + 48), bias_v);
                }

                for (int grp = 0; grp < 2; ++grp) {
                    const float dx = td_fp16_to_fp32(hd[grp]);
                    const __m128 vdx = _mm_set1_ps(dx);
                    const int goff = grp * 128;
                    const __m512i wa = w[grp * 2 + 0];
                    const __m512i wb = w[grp * 2 + 1];
                    const int32_t * bx = bias_xsum[di * 2 + grp];
                    int t = 0;
#if defined(TD_HAVE_AVX512_VNNI)
                    for (; t + 7 < n_tokens; t += 8) {
                        __m512i a0 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 0][ib].qs + goff)));
                        __m512i a1 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 1][ib].qs + goff)));
                        __m512i a2 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 2][ib].qs + goff)));
                        __m512i a3 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 3][ib].qs + goff)));
                        __m512i a4 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 4][ib].qs + goff)));
                        __m512i a5 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 5][ib].qs + goff)));
                        __m512i a6 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 6][ib].qs + goff)));
                        __m512i a7 = _mm512_dpbusd_epi32(td_avx512_zero(), wa, _mm512_loadu_si512((const void *) (ys[t + 7][ib].qs + goff)));

                        a0 = _mm512_dpbusd_epi32(a0, wb, _mm512_loadu_si512((const void *) (ys[t + 0][ib].qs + goff + 64)));
                        a1 = _mm512_dpbusd_epi32(a1, wb, _mm512_loadu_si512((const void *) (ys[t + 1][ib].qs + goff + 64)));
                        a2 = _mm512_dpbusd_epi32(a2, wb, _mm512_loadu_si512((const void *) (ys[t + 2][ib].qs + goff + 64)));
                        a3 = _mm512_dpbusd_epi32(a3, wb, _mm512_loadu_si512((const void *) (ys[t + 3][ib].qs + goff + 64)));
                        a4 = _mm512_dpbusd_epi32(a4, wb, _mm512_loadu_si512((const void *) (ys[t + 4][ib].qs + goff + 64)));
                        a5 = _mm512_dpbusd_epi32(a5, wb, _mm512_loadu_si512((const void *) (ys[t + 5][ib].qs + goff + 64)));
                        a6 = _mm512_dpbusd_epi32(a6, wb, _mm512_loadu_si512((const void *) (ys[t + 6][ib].qs + goff + 64)));
                        a7 = _mm512_dpbusd_epi32(a7, wb, _mm512_loadu_si512((const void *) (ys[t + 7][ib].qs + goff + 64)));

                        const __m128i d0 = _mm_sub_epi32(td_hsum4_512(a0, a1, a2, a3), _mm_loadu_si128((const __m128i *) (bx + t + 0)));
                        const __m128i d1 = _mm_sub_epi32(td_hsum4_512(a4, a5, a6, a7), _mm_loadu_si128((const __m128i *) (bx + t + 4)));
                        const __m128 dy0 = _mm_set_ps(ys[t + 3][ib].d[grp], ys[t + 2][ib].d[grp], ys[t + 1][ib].d[grp], ys[t + 0][ib].d[grp]);
                        const __m128 dy1 = _mm_set_ps(ys[t + 7][ib].d[grp], ys[t + 6][ib].d[grp], ys[t + 5][ib].d[grp], ys[t + 4][ib].d[grp]);
                        _mm_storeu_ps(sumf + t + 0, _mm_fmadd_ps(_mm_mul_ps(vdx, dy0), _mm_cvtepi32_ps(d0), _mm_loadu_ps(sumf + t + 0)));
                        _mm_storeu_ps(sumf + t + 4, _mm_fmadd_ps(_mm_mul_ps(vdx, dy1), _mm_cvtepi32_ps(d1), _mm_loadu_ps(sumf + t + 4)));
                    }
#endif
                    for (; t + 3 < n_tokens; t += 4) {
                        const block_q8_rht64 * y0 = &ys[t + 0][ib];
                        const block_q8_rht64 * y1 = &ys[t + 1][ib];
                        const block_q8_rht64 * y2 = &ys[t + 2][ib];
                        const block_q8_rht64 * y3 = &ys[t + 3][ib];
                        const __m512i a0 = td_avx512_dot128_u8(wa, wb, y0->qs + goff, ones_16);
                        const __m512i a1 = td_avx512_dot128_u8(wa, wb, y1->qs + goff, ones_16);
                        const __m512i a2 = td_avx512_dot128_u8(wa, wb, y2->qs + goff, ones_16);
                        const __m512i a3 = td_avx512_dot128_u8(wa, wb, y3->qs + goff, ones_16);
                        const __m128i dots = _mm_sub_epi32(td_hsum4_512(a0, a1, a2, a3), _mm_loadu_si128((const __m128i *) (bx + t)));
                        const __m128  vdy  = _mm_set_ps(y3->d[grp], y2->d[grp], y1->d[grp], y0->d[grp]);
                        _mm_storeu_ps(sumf + t, _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), _mm_loadu_ps(sumf + t)));
                    }
                    for (; t < n_tokens; ++t) {
                        const block_q8_rht64 * yt = &ys[t][ib];
                        const int32_t dot = td_hsum512_epi32(td_avx512_dot128_u8(wa, wb, yt->qs + goff, ones_16)) - bx[t];
                        sumf[t] += dx * yt->d[grp] * (float) dot;
                    }
                }
            }

            for (int t = 0; t < n_tokens; ++t) {
                out[t * out_stride + r] = sumf[t];
            }
        }
    }
}

#elif defined(__AVX2__)

static void td_avx2_mul_mat_tile_htwist(
        int k_bits, int nb, int n_rows, int n_tokens,
        const char * vx, size_t row_stride_x,
        const block_q8_rht64 * const * ys,
        float * out, int out_stride) {
    const td_avx2_consts c = td_make_avx2_consts();
    const size_t blk_size = (k_bits == 1) ? sizeof(block_td_h1)
                          : (k_bits == 2) ? sizeof(block_td_h2)
                          : (k_bits == 3) ? sizeof(block_td_h3)
                          : (k_bits == 4) ? sizeof(block_td_h4)
                                          : sizeof(block_td_h5);
    const size_t qs_bytes = (size_t) k_bits * 32;

    for (int t = 0; t < n_tokens; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            out[t * out_stride + r] = 0.0f;
        }
    }

    for (int ib0 = 0; ib0 < nb; ib0 += TD_HTWIST_IB_TILE) {
        const int ib_end = (ib0 + TD_HTWIST_IB_TILE < nb) ? (ib0 + TD_HTWIST_IB_TILE) : nb;

        for (int r = 0; r < n_rows; ++r) {
            float sumf[TD_BATCH_MAX_TOK];
            for (int t = 0; t < n_tokens; ++t) {
                sumf[t] = out[t * out_stride + r];
            }
            const uint8_t * row_ptr = (const uint8_t *) (vx + (size_t) r * row_stride_x);

            for (int ib = ib0; ib < ib_end; ++ib) {
                const uint8_t * blk = row_ptr + (size_t) ib * blk_size;
                ggml_half hd[2];
                memcpy(hd, blk, sizeof(hd));
                const uint8_t * qs = blk + sizeof(hd);
                const uint8_t * tw = qs + qs_bytes;

                for (int grp = 0; grp < 2; ++grp) {
                    __m256i u[4], aq[4], sq[4];
                    __m256 twm[4];
                    switch (k_bits) {
                        case 4:  td_avx2_unpack_u_h4(qs + grp*64, &c, u); break;
                        case 5:  td_avx2_unpack_u_h5(qs + grp*64, qs + 128 + grp*16, &c, u); break;
                        case 3:  td_avx2_unpack_u_h3(qs + grp*32, qs +  64 + grp*16, &c, u); break;
                        case 2:  td_avx2_unpack_u_h2(qs + grp*32, &c, u); break;
                        default: td_avx2_unpack_u_h1(qs + grp*16, &c, u); break;
                    }
                    td_avx2_u_to_aq_sq(k_bits, u, aq, sq);
                    td_avx2_tw_masks128(tw + grp * 4, c.tw_sh, twm);

                    const float dx = td_fp16_to_fp32(hd[grp]);
                    const __m128 vdx = _mm_set1_ps(dx);
                    const int goff = grp * 128;
                    int t = 0;
                    for (; t + 3 < n_tokens; t += 4) {
                        const block_q8_rht64 * y0 = &ys[t + 0][ib];
                        const block_q8_rht64 * y1 = &ys[t + 1][ib];
                        const block_q8_rht64 * y2 = &ys[t + 2][ib];
                        const block_q8_rht64 * y3 = &ys[t + 3][ib];
                        const __m256i c0 = td_avx2_dot128_signed_htwist(aq, sq, twm, y0->qs + goff, y0->qt + goff, c.ones_16);
                        const __m256i c1 = td_avx2_dot128_signed_htwist(aq, sq, twm, y1->qs + goff, y1->qt + goff, c.ones_16);
                        const __m256i c2 = td_avx2_dot128_signed_htwist(aq, sq, twm, y2->qs + goff, y2->qt + goff, c.ones_16);
                        const __m256i c3 = td_avx2_dot128_signed_htwist(aq, sq, twm, y3->qs + goff, y3->qt + goff, c.ones_16);
                        const __m128i dots = td_hsum4_256(c0, c1, c2, c3);
                        const __m128  vdy  = _mm_set_ps(y3->d[grp], y2->d[grp], y1->d[grp], y0->d[grp]);
                        _mm_storeu_ps(sumf + t, _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), _mm_loadu_ps(sumf + t)));
                    }
                    for (; t < n_tokens; ++t) {
                        const block_q8_rht64 * yt = &ys[t][ib];
                        const __m256i ct = td_avx2_dot128_signed_htwist(aq, sq, twm, yt->qs + goff, yt->qt + goff, c.ones_16);
                        sumf[t] += dx * yt->d[grp] * (float) td_hsum256_epi32(ct);
                    }
                }
            }

            for (int t = 0; t < n_tokens; ++t) {
                out[t * out_stride + r] = sumf[t];
            }
        }
    }
}

static inline __m256i td_avx2_dot128_u8(const __m256i w[4], const int8_t * yq, __m256i ones_16, bool pair_accum) {
    const __m256i p0 = _mm256_maddubs_epi16(w[0], _mm256_loadu_si256((const __m256i *) (yq +  0)));
    const __m256i p1 = _mm256_maddubs_epi16(w[1], _mm256_loadu_si256((const __m256i *) (yq + 32)));
    const __m256i p2 = _mm256_maddubs_epi16(w[2], _mm256_loadu_si256((const __m256i *) (yq + 64)));
    const __m256i p3 = _mm256_maddubs_epi16(w[3], _mm256_loadu_si256((const __m256i *) (yq + 96)));
    const __m256i p01 = _mm256_add_epi16(p0, p1);
    const __m256i p23 = _mm256_add_epi16(p2, p3);
    if (pair_accum) {
        return _mm256_add_epi32(_mm256_madd_epi16(p01, ones_16), _mm256_madd_epi16(p23, ones_16));
    }
    return _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones_16);
}

static void td_avx2_mul_mat_tile_polytope(
        bool is_f24, int nb, int n_rows, int n_tokens,
        const char * vx, size_t row_stride_x,
        const block_q8_rht64 * const * ys,
        float * out, int out_stride) {
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    const int32_t bias    = is_f24 ? 2 : 30;
    const __m256i bias_v  = _mm256_set1_epi8((char) bias);
    const size_t blk_size = is_f24 ? sizeof(block_td_f24) : sizeof(block_td_f600);

    for (int t = 0; t < n_tokens; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            out[t * out_stride + r] = 0.0f;
        }
    }

    int32_t bias_xsum[TD_POLY_IB_TILE * 2][TD_BATCH_MAX_TOK];

    for (int ib0 = 0; ib0 < nb; ib0 += TD_POLY_IB_TILE) {
        const int ib_cnt = (ib0 + TD_POLY_IB_TILE < nb) ? TD_POLY_IB_TILE : (nb - ib0);

        for (int di = 0; di < ib_cnt; ++di) {
            const int ib = ib0 + di;
            for (int grp = 0; grp < 2; ++grp) {
                const int goff = grp * 128;
                for (int t = 0; t < n_tokens; ++t) {
                    const int8_t * yq = ys[t][ib].qs + goff;
                    __m256i ps = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256((const __m256i *) (yq +  0)));
                    ps = _mm256_add_epi16(ps, _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256((const __m256i *) (yq + 32))));
                    ps = _mm256_add_epi16(ps, _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256((const __m256i *) (yq + 64))));
                    ps = _mm256_add_epi16(ps, _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256((const __m256i *) (yq + 96))));
                    bias_xsum[di * 2 + grp][t] = bias * td_hsum256_epi32(_mm256_madd_epi16(ps, ones_16));
                }
            }
        }

        for (int r = 0; r < n_rows; ++r) {
            float sumf[TD_BATCH_MAX_TOK];
            for (int t = 0; t < n_tokens; ++t) {
                sumf[t] = out[t * out_stride + r];
            }
            const uint8_t * row_ptr = (const uint8_t *) (vx + (size_t) r * row_stride_x);

            for (int di = 0; di < ib_cnt; ++di) {
                const int ib = ib0 + di;
                const uint8_t * blk = row_ptr + (size_t) ib * blk_size;
                ggml_half hd[2];
                memcpy(hd, blk, sizeof(hd));
                const uint8_t * qs = blk + sizeof(hd);

                for (int grp = 0; grp < 2; ++grp) {
                    __m256i w[4];
                    if (is_f24) {
                        const uint8_t * qg = qs + grp * 24;
                        w[0] = _mm256_add_epi8(td_avx2_load_f24_32_s8(qg +  0), bias_v);
                        w[1] = _mm256_add_epi8(td_avx2_load_f24_32_s8(qg +  6), bias_v);
                        w[2] = _mm256_add_epi8(td_avx2_load_f24_32_s8(qg + 12), bias_v);
                        w[3] = _mm256_add_epi8(td_avx2_load_f24_32_s8(qg + 18), bias_v);
                    } else {
                        const uint8_t * qg = qs + grp * 32;
                        w[0] = _mm256_add_epi8(td_avx2_load_f600_32_s8(qg +  0), bias_v);
                        w[1] = _mm256_add_epi8(td_avx2_load_f600_32_s8(qg +  8), bias_v);
                        w[2] = _mm256_add_epi8(td_avx2_load_f600_32_s8(qg + 16), bias_v);
                        w[3] = _mm256_add_epi8(td_avx2_load_f600_32_s8(qg + 24), bias_v);
                    }

                    const float dx = td_fp16_to_fp32(hd[grp]);
                    const __m128 vdx = _mm_set1_ps(dx);
                    const int goff = grp * 128;
                    const int32_t * bx = bias_xsum[di * 2 + grp];
                    int t = 0;
                    for (; t + 3 < n_tokens; t += 4) {
                        const block_q8_rht64 * y0 = &ys[t + 0][ib];
                        const block_q8_rht64 * y1 = &ys[t + 1][ib];
                        const block_q8_rht64 * y2 = &ys[t + 2][ib];
                        const block_q8_rht64 * y3 = &ys[t + 3][ib];
                        const __m256i a0 = td_avx2_dot128_u8(w, y0->qs + goff, ones_16, !is_f24);
                        const __m256i a1 = td_avx2_dot128_u8(w, y1->qs + goff, ones_16, !is_f24);
                        const __m256i a2 = td_avx2_dot128_u8(w, y2->qs + goff, ones_16, !is_f24);
                        const __m256i a3 = td_avx2_dot128_u8(w, y3->qs + goff, ones_16, !is_f24);
                        const __m128i dots = _mm_sub_epi32(td_hsum4_256(a0, a1, a2, a3), _mm_loadu_si128((const __m128i *) (bx + t)));
                        const __m128  vdy  = _mm_set_ps(y3->d[grp], y2->d[grp], y1->d[grp], y0->d[grp]);
                        _mm_storeu_ps(sumf + t, _mm_fmadd_ps(_mm_mul_ps(vdx, vdy), _mm_cvtepi32_ps(dots), _mm_loadu_ps(sumf + t)));
                    }
                    for (; t < n_tokens; ++t) {
                        const block_q8_rht64 * yt = &ys[t][ib];
                        const int32_t s0 = td_hsum256_epi32(td_avx2_dot128_u8(w, yt->qs + goff, ones_16, !is_f24));
                        sumf[t] += dx * yt->d[grp] * (float) (s0 - bx[t]);
                    }
                }
            }

            for (int t = 0; t < n_tokens; ++t) {
                out[t * out_stride + r] = sumf[t];
            }
        }
    }
}

#else

static void td_decode_group_q_i8(
        enum ggml_type type, const uint8_t * blk, int grp,
        int8_t q_out[128], uint32_t * tw32_out, bool * has_tw_out) {
    const uint8_t * qs = blk + 2 * sizeof(ggml_half);
    if (type == GGML_TYPE_TD_F24) {
        *has_tw_out = false;
        *tw32_out = 0;
        const uint8_t * qg = qs + grp * 24;
        for (int g = 0; g < 8; ++g) {
            const uint32_t p = (uint32_t) qg[3*g + 0] | ((uint32_t) qg[3*g + 1] << 8) | ((uint32_t) qg[3*g + 2] << 16);
            uint32_t w4[4] = {
                td_f24_lut[ p        & 63u],
                td_f24_lut[(p >>  6) & 63u],
                td_f24_lut[(p >> 12) & 63u],
                td_f24_lut[(p >> 18) & 63u],
            };
            memcpy(q_out + g * 16, w4, 16);
        }
        return;
    }
    if (type == GGML_TYPE_TD_F600) {
        *has_tw_out = false;
        *tw32_out = 0;
        const uint8_t * qg = qs + grp * 32;
        for (int c = 0; c < 32; ++c) {
            const uint32_t w = td_f600_lut[qg[c]];
            memcpy(q_out + c * 4, &w, 4);
        }
        return;
    }

    *has_tw_out = true;
    int k_bits = 4;
    switch (type) {
        case GGML_TYPE_TD_H1: k_bits = 1; break;
        case GGML_TYPE_TD_H2: k_bits = 2; break;
        case GGML_TYPE_TD_H3: k_bits = 3; break;
        case GGML_TYPE_TD_H4: k_bits = 4; break;
        default:              k_bits = 5; break;
    }
    const uint64_t tw = td_load_tw64(qs + (size_t) k_bits * 32);
    *tw32_out = (uint32_t) (tw >> (grp * 32));
    const int max_odd = (1 << k_bits) - 1;

    uint8_t u[128];
    if (k_bits == 1) {
        const uint8_t * qg = qs + grp * 16;
        for (int p = 0; p < 8; ++p) {
            for (int i = 0; i < 16; ++i) u[p * 16 + i] = (uint8_t) ((qg[i] >> p) & 1u);
        }
    } else if (k_bits == 2) {
        const uint8_t * qg = qs + grp * 32;
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qg[q * 16 + i];
                u[q * 64 +  0 + i] = (uint8_t) ( b       & 3u);
                u[q * 64 + 16 + i] = (uint8_t) ((b >> 2) & 3u);
                u[q * 64 + 32 + i] = (uint8_t) ((b >> 4) & 3u);
                u[q * 64 + 48 + i] = (uint8_t) ((b >> 6) & 3u);
            }
        }
    } else if (k_bits == 3) {
        const uint8_t * ql = qs + grp * 32;
        const uint8_t * qh = qs + 64 + grp * 16;
        for (int p = 0; p < 8; ++p) {
            const uint8_t * lp = ql + (p >> 2) * 16;
            const int lsh = (p & 3) * 2;
            for (int i = 0; i < 16; ++i) {
                u[p * 16 + i] = (uint8_t) (((lp[i] >> lsh) & 3u) | (((qh[i] >> p) & 1u) << 2));
            }
        }
    } else if (k_bits == 4) {
        const uint8_t * qg = qs + grp * 64;
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qg[g * 16 + i];
                u[g * 32 +  0 + i] = (uint8_t) (b & 0x0Fu);
                u[g * 32 + 16 + i] = (uint8_t) (b >> 4);
            }
        }
    } else {
        const uint8_t * ql = qs + grp * 64;
        const uint8_t * qh = qs + 128 + grp * 16;
        for (int p = 0; p < 8; ++p) {
            const uint8_t * lp = ql + (p >> 1) * 16;
            const int lsh = (p & 1) * 4;
            for (int i = 0; i < 16; ++i) {
                u[p * 16 + i] = (uint8_t) (((lp[i] >> lsh) & 0x0Fu) | (((qh[i] >> p) & 1u) << 4));
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        q_out[i] = (int8_t) (2 * (int) u[i] - max_odd);
    }
}

static void td_portable_mul_mat_tile(
        enum ggml_type type, int nb, int n_rows, int n_tokens,
        const char * vx, size_t row_stride_x,
        const block_q8_rht64 * const * ys,
        float * out, int out_stride) {
    const size_t blk_size = ggml_type_size(type);
    for (int r = 0; r < n_rows; ++r) {
        float sumf[TD_BATCH_MAX_TOK] = { 0.0f };
        const uint8_t * row_ptr = (const uint8_t *) (vx + (size_t) r * row_stride_x);

        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t * blk = row_ptr + (size_t) ib * blk_size;
            ggml_half hd[2];
            memcpy(hd, blk, sizeof(hd));

            for (int grp = 0; grp < 2; ++grp) {
                int8_t q[128];
                uint32_t tw32 = 0;
                bool has_tw = false;
                td_decode_group_q_i8(type, blk, grp, q, &tw32, &has_tw);
                const float dx = td_fp16_to_fp32(hd[grp]);
                const int goff = grp * 128;

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
                int8x16_t qv[8];
                uint8x16_t mv[8];
                for (int s = 0; s < 8; ++s) {
                    qv[s] = vld1q_s8(q + s * 16);
                    mv[s] = vld1q_u8(TD_TW4_MASK[(tw32 >> (4 * s)) & 15u]);
                }
                for (int t = 0; t < n_tokens; ++t) {
                    const int8_t * yq = ys[t][ib].qs + goff;
                    const int8_t * yt = ys[t][ib].qt + goff;
                    int32x4_t acc0 = vdupq_n_s32(0);
                    int32x4_t acc1 = vdupq_n_s32(0);
                    if (has_tw) {
                        for (int s = 0; s < 8; s += 2) {
                            const int8x16_t y0 = vbslq_s8(mv[s + 0], vld1q_s8(yt + (s + 0) * 16), vld1q_s8(yq + (s + 0) * 16));
                            const int8x16_t y1 = vbslq_s8(mv[s + 1], vld1q_s8(yt + (s + 1) * 16), vld1q_s8(yq + (s + 1) * 16));
                            acc0 = vdotq_s32(acc0, qv[s + 0], y0);
                            acc1 = vdotq_s32(acc1, qv[s + 1], y1);
                        }
                    } else {
                        for (int s = 0; s < 8; s += 2) {
                            acc0 = vdotq_s32(acc0, qv[s + 0], vld1q_s8(yq + (s + 0) * 16));
                            acc1 = vdotq_s32(acc1, qv[s + 1], vld1q_s8(yq + (s + 1) * 16));
                        }
                    }
                    sumf[t] += dx * ys[t][ib].d[grp] * (float) vaddvq_s32(vaddq_s32(acc0, acc1));
                }
#else
                for (int t = 0; t < n_tokens; ++t) {
                    const int8_t * yq = ys[t][ib].qs + goff;
                    const int8_t * yt = ys[t][ib].qt + goff;
                    int32_t sumi = 0;
                    if (has_tw) {
                        for (int c = 0; c < 32; ++c) {
                            const int8_t * ysrc = ((tw32 >> c) & 1u) ? (yt + 4*c) : (yq + 4*c);
                            sumi += (int32_t) q[4*c + 0] * (int32_t) ysrc[0]
                                  + (int32_t) q[4*c + 1] * (int32_t) ysrc[1]
                                  + (int32_t) q[4*c + 2] * (int32_t) ysrc[2]
                                  + (int32_t) q[4*c + 3] * (int32_t) ysrc[3];
                        }
                    } else {
                        for (int i = 0; i < 128; ++i) {
                            sumi += (int32_t) q[i] * (int32_t) yq[i];
                        }
                    }
                    sumf[t] += dx * ys[t][ib].d[grp] * (float) sumi;
                }
#endif
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            out[t * out_stride + r] = sumf[t];
        }
    }
}

#endif

void ggml_td_mul_mat_tile(
        enum ggml_type type, int n, int n_rows, int n_tokens,
        const void * GGML_RESTRICT vx, size_t row_stride_x,
        const void * const * vy_ptrs,
        float * GGML_RESTRICT out, int out_stride) {
    GGML_ASSERT(n % QK_TD == 0);
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= TD_BATCH_MAX_TOK);
    const int nb = n / QK_TD;
    const block_q8_rht64 * ys[TD_BATCH_MAX_TOK];
    for (int t = 0; t < n_tokens; ++t) {
        ys[t] = (const block_q8_rht64 *) vy_ptrs[t];
    }

#if defined(TD_HAVE_AVX512)
    switch (type) {
        case GGML_TYPE_TD_H4:   td_avx512_mul_mat_tile_htwist(4, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H5:   td_avx512_mul_mat_tile_htwist(5, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H3:   td_avx512_mul_mat_tile_htwist(3, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H2:   td_avx512_mul_mat_tile_htwist(2, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H1:   td_avx512_mul_mat_tile_htwist(1, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_F24:  td_avx512_mul_mat_tile_polytope(true,  nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_F600: td_avx512_mul_mat_tile_polytope(false, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        default: GGML_ABORT("unexpected Twindragon type");
    }
#elif defined(__AVX2__)
    switch (type) {
        case GGML_TYPE_TD_H4:   td_avx2_mul_mat_tile_htwist(4, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H5:   td_avx2_mul_mat_tile_htwist(5, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H3:   td_avx2_mul_mat_tile_htwist(3, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H2:   td_avx2_mul_mat_tile_htwist(2, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_H1:   td_avx2_mul_mat_tile_htwist(1, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_F24:  td_avx2_mul_mat_tile_polytope(true,  nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        case GGML_TYPE_TD_F600: td_avx2_mul_mat_tile_polytope(false, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride); break;
        default: GGML_ABORT("unexpected Twindragon type");
    }
#else
    td_portable_mul_mat_tile(type, nb, n_rows, n_tokens, (const char *) vx, row_stride_x, ys, out, out_stride);
#endif
}

// ============================================================================
// Oct1.5 vec_dot Kernels: Td-C2g-O15 & Td-C3g-O15
// ============================================================================

static inline int32_t td_dot128_s8(const uint32_t w[32], const int8_t * yq) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    for (int g = 0; g < 8; ++g) {
        acc = vdotq_s32(acc, vreinterpretq_s8_u32(vld1q_u32(w + 4*g)), vld1q_s8(yq + 16*g));
    }
    return vaddvq_s32(acc);
#elif defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (int g = 0; g < 4; ++g) {
        const __m256i wv  = _mm256_loadu_si256((const __m256i *) (w + 8*g));
        const __m256i xv  = _mm256_loadu_si256((const __m256i *) (yq + 32*g));
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
    }
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1))));
#else
    int32_t sumi = 0;
    for (int i = 0; i < 128; ++i) {
        sumi += (int32_t) (int8_t) (w[i/4] >> (8*(i & 3))) * (int32_t) yq[i];
    }
    return sumi;
#endif
}

#define DEFINE_TD_OCT15_VEC_DOT(name, block_t, T)                                               \
void ggml_vec_dot_##name##_q8_rht64(int n, float * GGML_RESTRICT s, size_t bs,                  \
        const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) { \
    GGML_ASSERT(nrc == 1);                                                                      \
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by);                                          \
    const int nb = n / QK_TD;                                                                   \
    const block_t        * GGML_RESTRICT x = (const block_t        *) vx;                       \
    const block_q8_rht64 * GGML_RESTRICT y = (const block_q8_rht64 *) vy;                       \
    float sumf = 0.0f;                                                                          \
    for (int ib = 0; ib < nb; ++ib) {                                                           \
        uint32_t p[32];                                                                         \
        td_oct15_unpack(x[ib].qs, p, (T));                                                      \
        for (int grp = 0; grp < 2; ++grp) {                                                     \
            uint32_t w[32];                                                                     \
            for (int m = 0; m < 16; ++m) {                                                      \
                w[2*m + 0] = td_oct15_decode(p[16*grp + m], 0, (T));                            \
                w[2*m + 1] = td_oct15_decode(p[16*grp + m], 1, (T));                            \
            }                                                                                   \
            const int32_t sumi = td_dot128_s8(w, y[ib].qs + grp*128);                           \
            sumf += GGML_FP16_TO_FP32(x[ib].d[grp]) * y[ib].d[grp] * (float) sumi;              \
        }                                                                                       \
    }                                                                                           \
    *s = sumf;                                                                                  \
}

DEFINE_TD_OCT15_VEC_DOT(td_c2g_o15, block_td_c2g_o15, 2)
DEFINE_TD_OCT15_VEC_DOT(td_c3g_o15, block_td_c3g_o15, 3)

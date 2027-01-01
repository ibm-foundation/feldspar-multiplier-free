/* fc_gemv_simd.c — per-ISA dequantize-and-multiply kernels.
 *
 * One file, five ISAs, selected by the compiler's own target macros so a
 * build never claims a kernel it did not actually compile. The registry
 * uses the SAME guards; runtime availability is a second, independent
 * gate (fc_cpu.c), because a binary built with -mavx512f can still land
 * on a CPU without it.
 *
 * Every variant here reads the shared decoded-weight cache (fc_dq_state)
 * and differs only in how it runs the integer dot product:
 *
 *   neon    vmull_s16 -> vpadalq_s32, widening every step
 *   avx2    _mm256_madd_epi16 into int32 lanes, widened every 8 steps
 *   avx512  _mm512_madd_epi16, same accumulation discipline
 *   vsx     vec_msum (multiply-sum with built-in accumulate)
 *   zvec    vec_mule + vec_mulo, summed into int32 lanes
 *
 * ACCUMULATOR SAFETY, the reason for "every 8 steps": one madd lane is
 * two products of |w| <= FC_W_MAX by |x| < 2^15. At the MEASURED bound
 * FC_W_MAX = 160 that is <= 2^23.3 per lane, so 8 accumulations reach
 * 2^26.3 — five bits of headroom inside int32. Even at the loose analytic
 * bound of 2560 the same schedule lands at 2^30.3 and still holds, which
 * is why the drain interval is 8 and not something tuned to the tighter
 * number: it stays correct if a future rate class widens the codebook.
 * The NEON path widens every step and needs no counter. Overflowing an
 * accumulator would be a correctness defect, not a rounding difference —
 * these kernels are required to be int64-identical to `ref`, and
 * fc_gemv_test proves it.
 *
 * Multiplier-free SIMD is NOT here yet: the multiplier-free row loop is
 * table-lookup-bound (see fc_gemv_lut.c) and vectorising it needs gather,
 * which only x86 has natively. DESIGN.md sec 7 records the plan and the
 * measurement that would justify it. Until then the portable `lut` kernel
 * is the multiplier-free path on every ISA — stated, not silently
 * substituted.
 */
/* No libc here on purpose: this translation unit must compile freestanding
 * so `make portability` can cross-check it for targets whose sysroot we do
 * not have on the build host. */
#include "fc_gemv_int.h"

/* Common prologue/epilogue for all variants below. */
#define FC_DQ_ENTER()                                                        \
    const fc_dq_state *st = state;                                           \
    const int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);               \
    if (!x16) { fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch); return; } \
    const size_t stride = st->row_stride

/* ============================================================== AArch64 */
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>

static void dq_neon(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x, int64_t *acc, void *state,
                    void *scratch)
{
    FC_DQ_ENTER();
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * stride;
        int64x2_t a0 = vdupq_n_s64(0), a1 = vdupq_n_s64(0);
        for (size_t i = 0; i < stride; i += 16) {
            int16x8_t w0 = vld1q_s16(w + i),     x0 = vld1q_s16(x16 + i);
            int16x8_t w1 = vld1q_s16(w + i + 8), x1 = vld1q_s16(x16 + i + 8);
#if defined(__aarch64__)
            a0 = vpadalq_s32(a0, vmull_s16(vget_low_s16(w0), vget_low_s16(x0)));
            a0 = vpadalq_s32(a0, vmull_high_s16(w0, x0));
            a1 = vpadalq_s32(a1, vmull_s16(vget_low_s16(w1), vget_low_s16(x1)));
            a1 = vpadalq_s32(a1, vmull_high_s16(w1, x1));
#else
            a0 = vpadalq_s32(a0, vmull_s16(vget_low_s16(w0), vget_low_s16(x0)));
            a0 = vpadalq_s32(a0, vmull_s16(vget_high_s16(w0), vget_high_s16(x0)));
            a1 = vpadalq_s32(a1, vmull_s16(vget_low_s16(w1), vget_low_s16(x1)));
            a1 = vpadalq_s32(a1, vmull_s16(vget_high_s16(w1), vget_high_s16(x1)));
#endif
        }
        a0 = vaddq_s64(a0, a1);
        acc[r] = vgetq_lane_s64(a0, 0) + vgetq_lane_s64(a0, 1);
    }
}

const fc_kernel fc_kernel_dq_neon = {
    .name = "dq-neon", .isa = "neon", .family = "dequant-and-multiply",
    .note = "vmull_s16 + vpadalq_s32, int64 accumulators throughout",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16, .rank = 20, .available = fc_cpu_has_neon,
    .prepare_bytes = fc_dq_prepare_bytes, .prepare = fc_dq_prepare, .release = fc_dq_release,
    .scratch_bytes = fc_dq_scratch, .gemv = dq_neon,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = fc_dq_wide16_rows,
};
#endif /* NEON */

/* ================================================================== x86 */
#if defined(__AVX2__)
#include <immintrin.h>

static inline __m256i widen_add(__m256i acc64, __m256i acc32)
{
    acc64 = _mm256_add_epi64(acc64,
              _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc32)));
    acc64 = _mm256_add_epi64(acc64,
              _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc32, 1)));
    return acc64;
}

static void dq_avx2(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x, int64_t *acc, void *state,
                    void *scratch)
{
    FC_DQ_ENTER();
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * stride;
        __m256i a64 = _mm256_setzero_si256();
        __m256i a32 = _mm256_setzero_si256();
        int n = 0;
        for (size_t i = 0; i < stride; i += 16) {
            __m256i wv = _mm256_loadu_si256((const __m256i *)(w + i));
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x16 + i));
            a32 = _mm256_add_epi32(a32, _mm256_madd_epi16(wv, xv));
            if (++n == 8) { a64 = widen_add(a64, a32);
                            a32 = _mm256_setzero_si256(); n = 0; }
        }
        if (n) a64 = widen_add(a64, a32);
        int64_t t[4];
        _mm256_storeu_si256((__m256i *)t, a64);
        acc[r] = t[0] + t[1] + t[2] + t[3];
    }
}

const fc_kernel fc_kernel_dq_avx2 = {
    .name = "dq-avx2", .isa = "avx2", .family = "dequant-and-multiply",
    .note = "_mm256_madd_epi16, int32 lanes widened to int64 every 8 steps",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16, .rank = 20, .available = fc_cpu_has_avx2,
    .prepare_bytes = fc_dq_prepare_bytes, .prepare = fc_dq_prepare, .release = fc_dq_release,
    .scratch_bytes = fc_dq_scratch, .gemv = dq_avx2,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = fc_dq_wide16_rows,
};
#endif /* AVX2 */

#if (defined(__AVX512F__) && defined(__AVX512BW__)) || \
    (defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)))
/* Per-function target attributes: without them this whole section
 * compiled OUT of every binary (Makefile never passed -mavx512*;
 * found 2026-08-27). Execution stays gated by .available. */
#define FC_AVX512_FN __attribute__((target("avx512f,avx512bw")))
#include <immintrin.h>

FC_AVX512_FN
static void dq_avx512(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                      uint32_t r0, uint32_t r1,
                      const int32_t *x, int64_t *acc, void *state,
                      void *scratch)
{
    FC_DQ_ENTER();
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * stride;
        __m512i a64 = _mm512_setzero_si512();
        __m512i a32 = _mm512_setzero_si512();
        int n = 0;
        for (size_t i = 0; i < stride; i += 32) {
            __m512i wv = _mm512_loadu_si512((const void *)(w + i));
            __m512i xv = _mm512_loadu_si512((const void *)(x16 + i));
            a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(wv, xv));
            if (++n == 8) {
                a64 = _mm512_add_epi64(a64,
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32)));
                a64 = _mm512_add_epi64(a64,
                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a32, 1)));
                a32 = _mm512_setzero_si512(); n = 0;
            }
        }
        if (n) {
            a64 = _mm512_add_epi64(a64,
                    _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32)));
            a64 = _mm512_add_epi64(a64,
                    _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a32, 1)));
        }
        acc[r] = _mm512_reduce_add_epi64(a64);
    }
}

/* N-plane int16 wide rows at 512-bit (32 int16 MACs per madd). Bound
 * chain: |w| <= 2^8 (dq cache int16 range gate) -> product <= 2^22,
 * pair-sum < 2^23, one 2048-element block = 64 madds per int32 lane
 * < 2^29; blocks widen into int64. */
FC_AVX512_FN
static int dq_wide16_avx512(void *state, uint32_t n_rows, uint32_t n_chunks,
                            uint32_t r0, uint32_t r1,
                            const int16_t *xp, uint32_t nplanes, int64_t *acc)
{
    const fc_dq_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * st->row_stride;
        for (uint32_t p = 0; p < nplanes; p++) {
            const int16_t *x = xp + (size_t)p * n;
            int64_t s = 0;
            size_t i = 0;
            while (i < n) {
                size_t end = n - i > 2048 ? i + 2048 : n;
                __m512i a32 = _mm512_setzero_si512();
                for (; i + 32 <= end; i += 32) {
                    __m512i wv = _mm512_loadu_si512((const void *)(w + i));
                    __m512i xv = _mm512_loadu_si512((const void *)(x + i));
                    a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(wv, xv));
                }
                s += _mm512_reduce_add_epi64(_mm512_add_epi64(
                         _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32)),
                         _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a32, 1))));
                for (; i < end; i++) s += (int64_t)w[i] * x[i];
            }
            acc[(size_t)p * n_rows + r] = s;
        }
    }
    return 0;
}

const fc_kernel fc_kernel_dq_avx512 = {
    .name = "dq-avx512", .isa = "avx512", .family = "dequant-and-multiply",
    .note = "_mm512_madd_epi16, int32 lanes widened to int64 every 8 steps",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16, .rank = 30, .available = fc_cpu_has_avx512,
    .prepare_bytes = fc_dq_prepare_bytes, .prepare = fc_dq_prepare, .release = fc_dq_release,
    .scratch_bytes = fc_dq_scratch, .gemv = dq_avx512,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = dq_wide16_avx512,
};
#endif /* AVX512 */

/* ================================================================ POWER */
#if defined(__VSX__)
#include <altivec.h>

static void dq_vsx(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                   uint32_t r0, uint32_t r1,
                   const int32_t *x, int64_t *acc, void *state,
                   void *scratch)
{
    FC_DQ_ENTER();
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * stride;
        __vector signed int a32 = { 0, 0, 0, 0 };
        int64_t a = 0;
        int n = 0;
        for (size_t i = 0; i < stride; i += 8) {
            __vector signed short wv = vec_xl(0, (const signed short *)(w + i));
            __vector signed short xv = vec_xl(0, (const signed short *)(x16 + i));
            /* vec_msum: 4 int lanes, each two products plus the running
             * lane — the accumulate is part of the instruction. */
            a32 = vec_msum(wv, xv, a32);
            if (++n == 8) {
                a += (int64_t)a32[0] + a32[1] + a32[2] + a32[3];
                a32 = (__vector signed int){ 0, 0, 0, 0 };
                n = 0;
            }
        }
        if (n) a += (int64_t)a32[0] + a32[1] + a32[2] + a32[3];
        acc[r] = a;
    }
}

const fc_kernel fc_kernel_dq_vsx = {
    .name = "dq-vsx", .isa = "vsx", .family = "dequant-and-multiply",
    .note = "vec_msum multiply-sum-accumulate, int32 lanes drained to "
            "int64 every 8 steps",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16, .rank = 20, .available = fc_cpu_has_vsx,
    .prepare_bytes = fc_dq_prepare_bytes, .prepare = fc_dq_prepare, .release = fc_dq_release,
    .scratch_bytes = fc_dq_scratch, .gemv = dq_vsx,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = fc_dq_wide16_rows,
};
#endif /* VSX */

/* ==================================================== IBM Z (s390x, VXRS) */
#if defined(__s390x__) && defined(__VEC__)
#include <vecintrin.h>

static void dq_zvec(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x, int64_t *acc, void *state,
                    void *scratch)
{
    FC_DQ_ENTER();
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * stride;
        __vector signed int a32 = { 0, 0, 0, 0 };
        int64_t a = 0;
        int n = 0;
        for (size_t i = 0; i < stride; i += 8) {
            __vector signed short wv = vec_xl(0, (const signed short *)(w + i));
            __vector signed short xv = vec_xl(0, (const signed short *)(x16 + i));
            /* Even/odd halfword products, then one add: z has no direct
             * multiply-sum for halfwords the way VSX does. Vector `+`
             * rather than vec_add — vecintrin.h does not define vec_add
             * for integer vectors, the operator is the documented spelling
             * on this target. */
            a32 = a32 + (vec_mule(wv, xv) + vec_mulo(wv, xv));
            if (++n == 8) {
                a += (int64_t)a32[0] + a32[1] + a32[2] + a32[3];
                a32 = (__vector signed int){ 0, 0, 0, 0 };
                n = 0;
            }
        }
        if (n) a += (int64_t)a32[0] + a32[1] + a32[2] + a32[3];
        acc[r] = a;
    }
}

const fc_kernel fc_kernel_dq_zvec = {
    .name = "dq-zvec", .isa = "zvec", .family = "dequant-and-multiply",
    .note = "vec_mule/vec_mulo halfword products summed into int32 lanes, "
            "drained to int64 every 8 steps",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16, .rank = 20, .available = fc_cpu_has_zvec,
    .prepare_bytes = fc_dq_prepare_bytes, .prepare = fc_dq_prepare, .release = fc_dq_release,
    .scratch_bytes = fc_dq_scratch, .gemv = dq_zvec,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = fc_dq_wide16_rows,
};
#endif /* s390x */

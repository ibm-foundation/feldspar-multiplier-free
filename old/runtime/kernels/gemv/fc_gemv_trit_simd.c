/* fc_gemv_trit_simd.c — ternary select-add kernels over unpacked trit
 * planes (FC_CODE_TRIT). Sibling of fc_gemv_simd.c: NO libc here, this TU
 * compiles freestanding so `make portability` can cross-check it for x86
 * (AVX2, AVX-512), POWER and Z. State is built by fc_gemv_trit.c.
 *
 * The datapath, per plane, per column i:  t = +1 -> acc += x_i,
 * t = -1 -> acc -= x_i, t = 0 -> nothing. Written branch-free as
 *     acc += (x & -(t > 0)) - (x & -(t < 0))
 * i.e. compare, AND with the resulting all-ones/all-zeros mask, add,
 * subtract. No multiply. The row answer is (2 * plane1 + plane2).
 *
 * RANGE GATE (DESIGN.md sec 4, the dequant family's discipline): int32
 * lane partials are exact while |partial| < 2^31. Under the gate
 * |x| <= FC_X_SAFE_MAX = 2^15 and with FC_TRIT_BLOCK = 4096 columns per
 * partial the bound is 2^27. Above the gate the call is handed to trit-ref
 * (int64 throughout); nothing is narrowed or clamped.
 *
 * Kernels:
 *   trit-sa    portable C, the loop above; the compiler's vectorizer
 *              lowers it to vector compare/and/add on the target ISA. On
 *              the M3 (2026-08-19) it MEASURES faster than the hand NEON
 *              version below, so it ranks above it for `auto`.
 *   trit-neon  NEON intrinsics: vcgtq/vcltq masks, vandq, vaddq/vsubq over
 *              int32x4 lanes, vaddvq drain per block.
 */
#include "fc_gemv_int.h"

static int trit_in_gate(const int32_t *x, uint32_t n_w)
{
    return fc_absmax(x, n_w) <= FC_X_SAFE_MAX;
}

/* -------------------------------------------------------------- portable */

static int64_t sa_plane(const int8_t *t, const int32_t *x, uint32_t n_w)
{
    int64_t total = 0;
    for (uint32_t b = 0; b < n_w; b += FC_TRIT_BLOCK) {
        uint32_t e = b + FC_TRIT_BLOCK < n_w ? b + FC_TRIT_BLOCK : n_w;
        int32_t part = 0;
        for (uint32_t i = b; i < e; i++) {
            int32_t mp = -(int32_t)(t[i] > 0);     /* all-ones if +1 */
            int32_t mm = -(int32_t)(t[i] < 0);     /* all-ones if -1 */
            part += (x[i] & mp) - (x[i] & mm);
        }
        total += part;
    }
    return total;
}

static void sa_gemv(const fc_trit_mat *m, uint32_t r0, uint32_t r1,
                    const int32_t *x, int64_t *acc, void *state, void *scratch)
{
    const fc_trit_state *st = state;
    if (!trit_in_gate(x, st->n_w)) {
        fc_gemv_trit_ref_raw(m, r0, r1, x, acc, NULL, scratch);
        return;
    }
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *p1 = st->t + ((size_t)r * st->dmax) * st->stride;
        int64_t a1 = sa_plane(p1, x, st->n_w);
        int64_t a2 = st->dmax > 1 ? sa_plane(p1 + st->stride, x, st->n_w) : 0;
        acc[r] = (a1 << 1) + a2;
    }
}

const fc_kernel fc_kernel_trit_sa = {
    .name = "trit-sa", .isa = "portable", .family = "ternary-select-add",
    .note = "unpacked int8 trit planes (1 B/weight/plane), branch-free "
            "compare/and/add select-add, block-drained int32 -> int64 "
            "(compiler-vectorized)",
    .multiplier_free = 1, .residency = FC_RES_LADDER, .rank = 20, .available = NULL, .code = FC_CODE_TRIT,
    .prepare_bytes_trit = fc_trit_prepare_bytes, .prepare_trit = fc_trit_prepare,
    .release = fc_trit_release, .scratch_bytes_trit = fc_trit_scratch,
    .gemv_trit = sa_gemv,
};

/* ------------------------------------------------------------------ NEON */
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>

static int64_t neon_plane(const int8_t *t, const int32_t *x, uint32_t n_w)
{
    int64_t total = 0;
    const int32x4_t zero = vdupq_n_s32(0);
    for (uint32_t b = 0; b < n_w; b += FC_TRIT_BLOCK) {
        uint32_t e = b + FC_TRIT_BLOCK < n_w ? b + FC_TRIT_BLOCK : n_w;
        int32x4_t acc = zero;
        uint32_t i = b;
        for (; i + 16 <= e; i += 16) {
            int8x16_t t8 = vld1q_s8(t + i);
            int16x8_t lo = vmovl_s8(vget_low_s8(t8));
            int16x8_t hi = vmovl_s8(vget_high_s8(t8));
            int32x4_t tv[4] = { vmovl_s16(vget_low_s16(lo)),
                                vmovl_s16(vget_high_s16(lo)),
                                vmovl_s16(vget_low_s16(hi)),
                                vmovl_s16(vget_high_s16(hi)) };
            for (int j = 0; j < 4; j++) {
                int32x4_t xv = vld1q_s32(x + i + 4 * j);
                uint32x4_t mp = vcgtq_s32(tv[j], zero);
                uint32x4_t mm = vcltq_s32(tv[j], zero);
                acc = vaddq_s32(acc, vandq_s32(xv, vreinterpretq_s32_u32(mp)));
                acc = vsubq_s32(acc, vandq_s32(xv, vreinterpretq_s32_u32(mm)));
            }
        }
        int32_t part = vaddvq_s32(acc);
        for (; i < e; i++) {
            int32_t mp = -(int32_t)(t[i] > 0), mm = -(int32_t)(t[i] < 0);
            part += (x[i] & mp) - (x[i] & mm);
        }
        total += part;
    }
    return total;
}

static void neon_gemv(const fc_trit_mat *m, uint32_t r0, uint32_t r1,
                      const int32_t *x, int64_t *acc, void *state,
                      void *scratch)
{
    const fc_trit_state *st = state;
    if (!trit_in_gate(x, st->n_w)) {
        fc_gemv_trit_ref_raw(m, r0, r1, x, acc, NULL, scratch);
        return;
    }
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *p1 = st->t + ((size_t)r * st->dmax) * st->stride;
        int64_t a1 = neon_plane(p1, x, st->n_w);
        int64_t a2 = st->dmax > 1 ? neon_plane(p1 + st->stride, x, st->n_w) : 0;
        acc[r] = (a1 << 1) + a2;
    }
}

const fc_kernel fc_kernel_trit_neon = {
    .name = "trit-neon", .isa = "neon", .family = "ternary-select-add",
    .note = "unpacked int8 trit planes, NEON compare-mask/and/add "
            "select-add over int32x4 lanes, block-drained into int64",
    .multiplier_free = 1, .residency = FC_RES_LADDER, .rank = 15, .available = fc_cpu_has_neon,
    .code = FC_CODE_TRIT,
    .prepare_bytes_trit = fc_trit_prepare_bytes, .prepare_trit = fc_trit_prepare,
    .release = fc_trit_release, .scratch_bytes_trit = fc_trit_scratch,
    .gemv_trit = neon_gemv,
};
#endif

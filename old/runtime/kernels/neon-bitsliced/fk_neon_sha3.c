/* fk_neon_sha3.c — CSA variant with the FEAT_SHA3 3-op full adder:
 *   sum = EOR3(a,b,c);  t = EOR(a,b);  carry = BIT/BSL(t ? c : a)
 * i.e. eor3 + eor + bit, versus eor + eor + bsl (+ the mov the register
 * allocator needs to preserve the mask) on pre-SHA3 parts. This is the
 * whole point of the TU split: it is compiled -march=armv8.2-a+sha3 and
 * reached only through runtime dispatch (fk_has_sha3), so no SHA3
 * instruction ever executes on a pre-SHA3 part.
 */
#include "fk_gemv.h"
#include "fk_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#ifndef __ARM_FEATURE_SHA3
#error "fk_neon_sha3.c must be compiled with -march=armv8.2-a+sha3"
#endif
#include <arm_neon.h>

/* The carry BIT is a single asm so the compiler cannot canonicalize the
 * select into and/and/orr — eor3 + eor + bit is the audited sequence.
 * bit vd,vn,vm inserts vn where vm is set: carry = (a & ~u) | (c & u)
 * with u = a^b, i.e. majority(a,b,c). */
#define QK_CSA3(sum, carry, a, b, c) do {       \
    uint8x16_t a_ = (a), b_ = (b), c_ = (c);    \
    uint8x16_t u_ = veorq_u8(a_, b_);           \
    uint8x16_t m_ = a_;                         \
    (sum) = veor3q_u8(a_, b_, c_);              \
    __asm__("bit %0.16b, %1.16b, %2.16b"        \
            : "+w"(m_) : "w"(c_), "w"(u_));     \
    (carry) = m_;                               \
} while (0)

static inline uint32_t andpop_csa_eor3(const uint8_t *a, const uint8_t *x,
                                       int chunks) {
    uint8x16_t ones = vdupq_n_u8(0), twos = vdupq_n_u8(0);
    uint16x8_t acc4 = vdupq_n_u16(0), acc1 = vdupq_n_u16(0);
    int c = 0;
    for (; c + 4 <= chunks; c += 4) {
        uint8x16_t d0 = vandq_u8(vld1q_u8(a + 16*c),      vld1q_u8(x + 16*c));
        uint8x16_t d1 = vandq_u8(vld1q_u8(a + 16*(c+1)),  vld1q_u8(x + 16*(c+1)));
        uint8x16_t d2 = vandq_u8(vld1q_u8(a + 16*(c+2)),  vld1q_u8(x + 16*(c+2)));
        uint8x16_t d3 = vandq_u8(vld1q_u8(a + 16*(c+3)),  vld1q_u8(x + 16*(c+3)));
        uint8x16_t c0, c1, c2;
        QK_CSA3(ones, c0, ones, d0, d1);
        QK_CSA3(ones, c1, ones, d2, d3);
        QK_CSA3(twos, c2, twos, c0, c1);
        acc4 = vpadalq_u8(acc4, vcntq_u8(c2));   /* weight 4 */
    }
    for (; c < chunks; c++) {
        uint8x16_t p = vandq_u8(vld1q_u8(a + 16 * c), vld1q_u8(x + 16 * c));
        acc1 = vpadalq_u8(acc1, vcntq_u8(p));
    }
    return 4u * vaddlvq_u16(acc4)
         + 2u * vaddlvq_u16(vpaddlq_u8(vcntq_u8(twos)))
         +      vaddlvq_u16(vpaddlq_u8(vcntq_u8(ones)))
         +      vaddlvq_u16(acc1);
}

FK_GEMV_DRIVER(fk_gemv_csa_eor3, andpop_csa_eor3)

#endif /* __aarch64__ */

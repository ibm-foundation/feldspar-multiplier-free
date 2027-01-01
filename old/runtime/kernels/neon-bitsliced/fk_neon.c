/* fk_neon.c — generic NEON variants of the bit-sliced ternary×u8 GEMV.
 *   direct : AND -> CNT -> UADALP per 128-bit chunk (one popcount per product)
 *   csa    : Harley-Seal 3:2 carry-save reduction, one CNT per 4 products
 * This TU is pinned to -march=armv8.2-a+nosha3 so the compiler cannot
 * fuse eor+eor into eor3 behind the dispatcher's back on native +sha3
 * hosts; the EOR3 full adder lives in fk_neon_sha3.c.
 */
#include "fk_gemv.h"
#include "fk_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

/* 3:2 full adder, generic NEON: eor + eor + bsl.
 * sum = a^b^c;  carry = majority(a,b,c) = (a^b) ? c : a.
 * The carry BSL is a single asm so the compiler cannot canonicalize the
 * select into and/and/orr — the audited sequence is the experiment. */
#define QK_CSA(sum, carry, a, b, c) do {        \
    uint8x16_t a_ = (a), c_ = (c);              \
    uint8x16_t u_ = veorq_u8(a_, (b));          \
    uint8x16_t m_ = u_;                         \
    (sum) = veorq_u8(u_, c_);                   \
    __asm__("bsl %0.16b, %1.16b, %2.16b"        \
            : "+w"(m_) : "w"(c_), "w"(a_));     \
    (carry) = m_;                               \
} while (0)

static inline uint32_t andpop_direct(const uint8_t *a, const uint8_t *x,
                                     int chunks) {
    uint16x8_t acc = vdupq_n_u16(0);
    for (int c = 0; c < chunks; c++) {
        uint8x16_t p = vandq_u8(vld1q_u8(a + 16 * c), vld1q_u8(x + 16 * c));
        acc = vpadalq_u8(acc, vcntq_u8(p));
    }
    return vaddlvq_u16(acc);
}

static inline uint32_t andpop_csa(const uint8_t *a, const uint8_t *x,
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
        QK_CSA(ones, c0, ones, d0, d1);
        QK_CSA(ones, c1, ones, d2, d3);
        QK_CSA(twos, c2, twos, c0, c1);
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

FK_GEMV_DRIVER(fk_gemv_direct, andpop_direct)
FK_GEMV_DRIVER(fk_gemv_csa,    andpop_csa)

#endif /* __aarch64__ */

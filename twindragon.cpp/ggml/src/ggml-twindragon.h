#pragma once

// Decoding of E-Twist pair codes, shared by the reference and CPU kernels.
// Include after ggml-common.h with GGML_COMMON_IMPL_C defined.

#include <stdint.h>

// adds four packed int8 lanes
static inline uint32_t td_add_i8x4(uint32_t a, uint32_t b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

// decodes chunk 0 or 1 of a pair code; t is the number of tail digits (2 or 3)
static inline uint32_t td_etwist_decode(uint32_t p, int chunk, int t) {
    const uint32_t h    = (p >> (7*chunk)) & 0x7Fu;
    const uint32_t d0   = (p >> 14) & 3u;
    const uint32_t slot = (h * 171u) >> 12;
    if (t == 2) {
        const uint32_t hi = (p >> (16 + 2*chunk)) & 3u;
        return td_add_i8x4(td_etwist_head_t2_lut[h], td_etwist_tail_t2_lut[(slot << 4) | d0 | (hi << 2)]);
    }
    const uint32_t hi = (p >> (16 + 4*chunk)) & 15u;
    return td_add_i8x4(td_etwist_head_t3_lut[h], td_etwist_tail_t3_lut[(slot << 6) | d0 | (hi << 2)]);
}

static inline void td_etwist_unpack(const uint8_t * qs, uint32_t p[32], int t) {
    if (t == 2) {
        for (int g = 0; g < 8; ++g) {
            const uint8_t * b = qs + 10*g;
            for (int k = 0; k < 4; ++k) {
                const int bit = 20*k;
                const uint32_t w = (uint32_t) b[bit/8] | ((uint32_t) b[bit/8 + 1] << 8) | ((uint32_t) b[bit/8 + 2] << 16);
                p[4*g + k] = (w >> (bit & 7)) & 0xFFFFFu;
            }
        }
    } else {
        for (int m = 0; m < 32; ++m) {
            p[m] = (uint32_t) qs[3*m] | ((uint32_t) qs[3*m + 1] << 8) | ((uint32_t) qs[3*m + 2] << 16);
        }
    }
}

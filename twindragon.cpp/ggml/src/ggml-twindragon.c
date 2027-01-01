// Twindragon Hurwitz-Twist (H1..H5) & 4D Polytope (F24-6, F600-8) quantization & dequantization
// All 7 rate classes share 256-weight super-blocks (QK_TD = QK_K = 256), 4 RHT-64 sub-blocks,
// 2 FP16 group-128 scales d[2], and 64 quaternion 4-weight chunks.

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml-threading.h"
#include "ggml-twindragon.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Orthonormal 64-point Randomized Hadamard Transform (RHT-64)
// ============================================================================

static inline void td_fwht64_f32(float v[64]) {
    for (int h = 1; h < 64; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

static inline void td_rht64_forward_f32(const float * GGML_RESTRICT src, float * GGML_RESTRICT dst) {
    const uint64_t smask = TD_RHT64_SIGN_MASK;
    for (int i = 0; i < 64; ++i) {
        dst[i] = ((smask >> i) & 1ULL) ? -src[i] : src[i];
    }
    td_fwht64_f32(dst);
    for (int i = 0; i < 64; ++i) {
        dst[i] *= 0.125f; // 1 / sqrt(64)
    }
}

static inline void td_rht64_inverse_f32(float v[64]) {
    const uint64_t smask = TD_RHT64_SIGN_MASK;
    td_fwht64_f32(v);
    for (int i = 0; i < 64; ++i) {
        const float s = ((smask >> i) & 1ULL) ? -0.125f : 0.125f;
        v[i] *= s;
    }
}

// ============================================================================
// Hurwitz-Twist (H1..H5) Helpers: Pack / Unpack / Exact O(1) Quantizer
// ============================================================================

// The quantizers below follow the Rust reference in twindragon-ptq operation for operation, in double
// precision and in the same order, so both engines write byte-identical tensors. Keep them in step, and
// keep this file compiled with -ffp-contract=off.

static void td_rht64_forward_f64(const float * GGML_RESTRICT src, double * GGML_RESTRICT v) {
    const uint64_t smask = TD_RHT64_SIGN_MASK;
    for (int i = 0; i < 64; ++i) {
        const double x = (double) src[i];
        v[i] = ((smask >> i) & 1ULL) ? -x : x;
    }
    for (int h = 1; h < 64; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = i; j < i + h; ++j) {
                const double a = v[j];
                const double b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        v[i] *= 0.125;
    }
}

// round to binary16 (ties up, subnormals truncated), as the reference does
static double td_round_f16(double v) {
    union { float f; uint32_t u; } c;
    c.f = (float) v;
    const uint32_t sign = (c.u >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((c.u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = c.u & 0x007FFFFFu;
    uint32_t h;
    if (exp <= 0) {
        h = exp < -10 ? sign : (sign | ((mant | 0x00800000u) >> (14 - exp)));
    } else if (exp >= 31) {
        h = sign | 0x7C00u;
    } else {
        const uint32_t r = (mant + 0x00001000u) >> 13;
        h = r == 0x0400u ? (sign | ((uint32_t) (exp + 1) << 10)) : (sign | ((uint32_t) exp << 10) | r);
    }
    return (double) GGML_FP16_TO_FP32((ggml_half) h);
}

static inline int td_round_odd(double x, int max_odd) {
    const double f = floor(x * 0.5);
    if (f < -64.0) return -max_odd;
    if (f >  64.0) return  max_odd;
    int q = (int) f * 2 + 1;
    if (q < -max_odd) q = -max_odd;
    if (q >  max_odd) q =  max_odd;
    return q;
}

// Exact nearest H-Twist codeword; writes the decoded vector and, if requested, its code
static inline void td_quantize_chunk_htwist(
    const double v[4], int k_bits, uint8_t * u_out, uint8_t * tw_out, double w_out[4]) {

    const int max_odd = (1 << k_bits) - 1;
    int    q0[4], q1[4];
    double e0 = 0.0, e1 = 0.0;
    double w1[4];

    // t = 0: odd coset
    for (int i = 0; i < 4; ++i) {
        q0[i] = td_round_odd(v[i], max_odd);
        const double d = v[i] - (double) q0[i];
        e0 += d*d;
    }

    // t = 1: w = beta * q, with q rounded from (beta_bar / 2) * v
    q1[0] = td_round_odd(-0.5 * (v[0] + v[1]), max_odd);
    q1[1] = td_round_odd( 0.5 * (v[0] - v[1]), max_odd);
    q1[2] = td_round_odd(-0.5 * (v[2] + v[3]), max_odd);
    q1[3] = td_round_odd( 0.5 * (v[2] - v[3]), max_odd);
    w1[0] = (double) (-q1[0] + q1[1]);
    w1[1] = (double) (-q1[0] - q1[1]);
    w1[2] = (double) (-q1[2] + q1[3]);
    w1[3] = (double) (-q1[2] - q1[3]);
    for (int i = 0; i < 4; ++i) {
        const double d = v[i] - w1[i];
        e1 += d*d;
    }

    const int tw = !(e0 <= e1);
    for (int i = 0; i < 4; ++i) {
        w_out[i] = tw ? w1[i] : (double) q0[i];
        if (u_out) { u_out[i] = (uint8_t) (((tw ? q1[i] : q0[i]) + max_odd) >> 1); }
    }
    if (tw_out) { *tw_out = (uint8_t) tw; }
}

// Scale of one group of 128 rotated weights under diagonal weights h
static double td_calibrate_htwist_scale(const double ws[128], const double h[128], int k_bits) {
    double w_ss = 0.0, h_sum = 0.0, w_absmax = 0.0;
    for (int i = 0; i < 128; ++i) {
        const double aw = fabs(ws[i]);
        if (aw > w_absmax) w_absmax = aw;
        w_ss  += h[i] * ws[i] * ws[i];
        h_sum += h[i];
    }
    const double rms = sqrt(w_ss / (h_sum > 1e-12 ? h_sum : 1e-12));
    if (rms < 1e-15) {
        return 0.0;
    }
    const double max_odd = (double) ((1 << k_bits) - 1);
    const double s0 = k_bits == 1 ? rms * 0.75 : rms / (max_odd * 0.42);

    static const double mults[9] = { 0.45, 0.58, 0.70, 0.82, 0.94, 1.06, 1.20, 1.38, 1.60 };
    static const double peaks[5] = { 0.55, 0.70710678, 0.85, 1.0, 1.05 }; // for heavy-tailed rows
    double cand[14];
    int n_cand = 0;
    for (int i = 0; i < 9; ++i) cand[n_cand++] = s0 * mults[i];
    const double s_peak = w_absmax / max_odd;
    if (s_peak > s0 * 1.45) {
        for (int i = 0; i < 5; ++i) cand[n_cand++] = s_peak * peaks[i];
    }

    double best_scale = s0;
    double best_err   = INFINITY;
    for (int n = 0; n < n_cand; ++n) {
        const double inv_s = 1.0 / cand[n];
        double num = 0.0, den = 0.0;
        double q[128];
        for (int c = 0; c < 32; ++c) {
            const double v[4] = { ws[4*c]*inv_s, ws[4*c + 1]*inv_s, ws[4*c + 2]*inv_s, ws[4*c + 3]*inv_s };
            td_quantize_chunk_htwist(v, k_bits, NULL, NULL, q + 4*c);
            for (int i = 4*c; i < 4*c + 4; ++i) {
                num += h[i] * ws[i] * q[i];
                den += h[i] * q[i] * q[i];
            }
        }
        if (den > 1e-12 && num > 0.0) {
            double s_opt = td_round_f16(num / den);
            if (!(s_opt > 1e-7)) s_opt = 1e-7;
            double err = 0.0;
            for (int i = 0; i < 128; ++i) {
                const double d = ws[i] - q[i] * s_opt;
                err += h[i] * d * d;
            }
            if (err < best_err) {
                best_err   = err;
                best_scale = s_opt;
            }
        }
    }
    return best_scale;
}

static void td_pack_htwist_qs(const uint8_t u_blk[QK_TD], uint8_t * dst, int k_bits) {
    switch (k_bits) {
        case 1:
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = 0;
                    for (int p = 0; p < 8; ++p) {
                        byte |= (uint8_t) ((u_blk[base + p*16 + i] & 1u) << p);
                    }
                    dst[h*16 + i] = byte;
                }
            }
            break;
        case 2:
            for (int g = 0; g < 4; ++g) {
                const int base = g * 64;
                for (int i = 0; i < 16; ++i) {
                    dst[g*16 + i] = (uint8_t) (
                          (u_blk[base +      i] & 3u)
                        | ((u_blk[base + 16 + i] & 3u) << 2)
                        | ((u_blk[base + 32 + i] & 3u) << 4)
                        | ((u_blk[base + 48 + i] & 3u) << 6));
                }
            }
            break;
        case 3:
            for (int g = 0; g < 4; ++g) {
                const int base = g * 64;
                for (int i = 0; i < 16; ++i) {
                    dst[g*16 + i] = (uint8_t) (
                          (u_blk[base +      i] & 3u)
                        | ((u_blk[base + 16 + i] & 3u) << 2)
                        | ((u_blk[base + 32 + i] & 3u) << 4)
                        | ((u_blk[base + 48 + i] & 3u) << 6));
                }
            }
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = 0;
                    for (int p = 0; p < 8; ++p) {
                        byte |= (uint8_t) (((u_blk[base + p*16 + i] >> 2) & 1u) << p);
                    }
                    dst[64 + h*16 + i] = byte;
                }
            }
            break;
        case 4:
            for (int g = 0; g < 8; ++g) {
                const int base = g * 32;
                for (int i = 0; i < 16; ++i) {
                    dst[g*16 + i] = (uint8_t) (
                          (u_blk[base +      i] & 0x0Fu)
                        | ((u_blk[base + 16 + i] & 0x0Fu) << 4));
                }
            }
            break;
        case 5:
            for (int g = 0; g < 8; ++g) {
                const int base = g * 32;
                for (int i = 0; i < 16; ++i) {
                    dst[g*16 + i] = (uint8_t) (
                          (u_blk[base +      i] & 0x0Fu)
                        | ((u_blk[base + 16 + i] & 0x0Fu) << 4));
                }
            }
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = 0;
                    for (int p = 0; p < 8; ++p) {
                        byte |= (uint8_t) (((u_blk[base + p*16 + i] >> 4) & 1u) << p);
                    }
                    dst[128 + h*16 + i] = byte;
                }
            }
            break;
        default:
            GGML_ABORT("invalid Twindragon H-Twist k_bits");
    }
}

static void td_unpack_htwist_qs(const uint8_t * qs, uint8_t u_blk[QK_TD], int k_bits) {
    switch (k_bits) {
        case 1:
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[h*16 + i];
                    for (int p = 0; p < 8; ++p) {
                        u_blk[base + p*16 + i] = (uint8_t) ((byte >> p) & 1u);
                    }
                }
            }
            break;
        case 2:
            for (int g = 0; g < 4; ++g) {
                const int base = g * 64;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[g*16 + i];
                    u_blk[base +      i] = (uint8_t) ( byte       & 3u);
                    u_blk[base + 16 + i] = (uint8_t) ((byte >> 2) & 3u);
                    u_blk[base + 32 + i] = (uint8_t) ((byte >> 4) & 3u);
                    u_blk[base + 48 + i] = (uint8_t) ((byte >> 6) & 3u);
                }
            }
            break;
        case 3:
            for (int g = 0; g < 4; ++g) {
                const int base = g * 64;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[g*16 + i];
                    u_blk[base +      i] = (uint8_t) ( byte       & 3u);
                    u_blk[base + 16 + i] = (uint8_t) ((byte >> 2) & 3u);
                    u_blk[base + 32 + i] = (uint8_t) ((byte >> 4) & 3u);
                    u_blk[base + 48 + i] = (uint8_t) ((byte >> 6) & 3u);
                }
            }
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[64 + h*16 + i];
                    for (int p = 0; p < 8; ++p) {
                        u_blk[base + p*16 + i] |= (uint8_t) (((byte >> p) & 1u) << 2);
                    }
                }
            }
            break;
        case 4:
            for (int g = 0; g < 8; ++g) {
                const int base = g * 32;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[g*16 + i];
                    u_blk[base +      i] = (uint8_t) ( byte       & 0x0Fu);
                    u_blk[base + 16 + i] = (uint8_t) ((byte >> 4) & 0x0Fu);
                }
            }
            break;
        case 5:
            for (int g = 0; g < 8; ++g) {
                const int base = g * 32;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[g*16 + i];
                    u_blk[base +      i] = (uint8_t) ( byte       & 0x0Fu);
                    u_blk[base + 16 + i] = (uint8_t) ((byte >> 4) & 0x0Fu);
                }
            }
            for (int h = 0; h < 2; ++h) {
                const int base = h * 128;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[128 + h*16 + i];
                    for (int p = 0; p < 8; ++p) {
                        u_blk[base + p*16 + i] |= (uint8_t) (((byte >> p) & 1u) << 4);
                    }
                }
            }
            break;
        default:
            GGML_ABORT("invalid Twindragon H-Twist k_bits");
    }
}

static void td_quantize_block_htwist(
    const float * GGML_RESTRICT x,
    const float * GGML_RESTRICT imp, // optional 256 importance weights (NULL if none)
    int k_bits,
    ggml_half d_out[2],
    uint8_t * qs_out,
    uint8_t tw_out[8]) {

    double xr[QK_TD];
    double h [QK_TD];
    for (int s = 0; s < 4; ++s) {
        td_rht64_forward_f64(x + s*64, xr + s*64);
        // the rotation spreads diagonal importance evenly over its 64 elements
        double w = 1.0;
        if (imp) {
            double sum = 0.0;
            for (int j = 0; j < 64; ++j) {
                const double v = (double) imp[s*64 + j];
                sum += v > 1e-12 ? v : 1e-12;
            }
            w = sum / 64.0;
            if (!(w > 1e-12)) w = 1e-12;
        }
        for (int j = 0; j < 64; ++j) h[s*64 + j] = w;
    }

    uint8_t  u_blk[QK_TD];
    uint64_t tw_mask = 0;
    for (int grp = 0; grp < 2; ++grp) {
        const double * xg = xr + grp*128;
        const double scale = td_calibrate_htwist_scale(xg, h + grp*128, k_bits);
        const double inv_s = scale > 1e-15 ? 1.0 / scale : 0.0;
        d_out[grp] = GGML_FP32_TO_FP16((float) scale);
        for (int c = 0; c < 32; ++c) {
            const double v[4] = { xg[4*c]*inv_s, xg[4*c + 1]*inv_s, xg[4*c + 2]*inv_s, xg[4*c + 3]*inv_s };
            double  w[4];
            uint8_t tw;
            td_quantize_chunk_htwist(v, k_bits, u_blk + grp*128 + 4*c, &tw, w);
            tw_mask |= (uint64_t) tw << (grp*32 + c);
        }
    }

    td_pack_htwist_qs(u_blk, qs_out, k_bits);
    for (int i = 0; i < 8; ++i) {
        tw_out[i] = (uint8_t) ((tw_mask >> (8 * i)) & 0xFFu);
    }
}

static void td_dequantize_block_htwist(
    const ggml_half d_in[2],
    const uint8_t * qs_in,
    const uint8_t tw_in[8],
    int k_bits,
    float * GGML_RESTRICT y) {

    const int max_odd = (1 << k_bits) - 1;
    uint8_t u_blk[QK_TD];
    td_unpack_htwist_qs(qs_in, u_blk, k_bits);

    uint64_t tw_mask = 0;
    for (int i = 0; i < 8; ++i) {
        tw_mask |= ((uint64_t) tw_in[i]) << (8 * i);
    }

    const float d0 = GGML_FP16_TO_FP32(d_in[0]);
    const float d1 = GGML_FP16_TO_FP32(d_in[1]);

    for (int s = 0; s < 4; ++s) {
        const float d = (s < 2) ? d0 : d1;
        float buf[64];
        for (int lc = 0; lc < 16; ++lc) {
            const int c = s*16 + lc;
            const int a = 2 * (int) u_blk[4*c + 0] - max_odd;
            const int b = 2 * (int) u_blk[4*c + 1] - max_odd;
            const int e = 2 * (int) u_blk[4*c + 2] - max_odd;
            const int f = 2 * (int) u_blk[4*c + 3] - max_odd;
            if ((tw_mask >> c) & 1ULL) {
                buf[4*lc + 0] = d * (float) (-a + b);
                buf[4*lc + 1] = d * (float) (-a - b);
                buf[4*lc + 2] = d * (float) (-e + f);
                buf[4*lc + 3] = d * (float) (-e - f);
            } else {
                buf[4*lc + 0] = d * (float) a;
                buf[4*lc + 1] = d * (float) b;
                buf[4*lc + 2] = d * (float) e;
                buf[4*lc + 3] = d * (float) f;
            }
        }
        td_rht64_inverse_f32(buf);
        memcpy(y + s*64, buf, 64 * sizeof(float));
    }
}

// ============================================================================
// Polytope Codebooks: Twindragon-24 (F24-6) & Twindragon-600 (F600-8)
// ============================================================================

static inline uint8_t td_nearest_lut_chunk(
    const float v[4], const uint32_t * lut, int lut_size, int8_t w_out[4]) {

    float best_d2 = 1e38f;
    uint8_t best_idx = 0;
    int8_t best_w[4] = { 0, 0, 0, 0 };
    for (int idx = 0; idx < lut_size; ++idx) {
        const uint32_t p = lut[idx];
        const int8_t w0 = (int8_t) ( p        & 0xFFu);
        const int8_t w1 = (int8_t) ((p >>  8) & 0xFFu);
        const int8_t w2 = (int8_t) ((p >> 16) & 0xFFu);
        const int8_t w3 = (int8_t) ((p >> 24) & 0xFFu);
        const float e0 = v[0] - (float) w0;
        const float e1 = v[1] - (float) w1;
        const float e2 = v[2] - (float) w2;
        const float e3 = v[3] - (float) w3;
        const float d2 = e0*e0 + e1*e1 + e2*e2 + e3*e3;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = (uint8_t) idx;
            best_w[0] = w0;
            best_w[1] = w1;
            best_w[2] = w2;
            best_w[3] = w3;
        }
    }
    w_out[0] = best_w[0];
    w_out[1] = best_w[1];
    w_out[2] = best_w[2];
    w_out[3] = best_w[3];
    return best_idx;
}

static void td_quantize_block_polytope(
    const float * GGML_RESTRICT x,
    const float * GGML_RESTRICT imp,
    const uint32_t * lut,
    int lut_size,
    float init_div,
    ggml_half d_out[2],
    uint8_t idx_out[64]) {

    float xr[QK_TD];
    for (int s = 0; s < 4; ++s) {
        td_rht64_forward_f32(x + s*64, xr + s*64);
    }

    float imp_sub[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    if (imp != NULL) {
        for (int s = 0; s < 4; ++s) {
            float sum = 0.0f;
            for (int j = 0; j < 64; ++j) sum += imp[s*64 + j] > 1e-12f ? imp[s*64 + j] : 1e-12f;
            imp_sub[s] = sum * (1.0f / 64.0f);
        }
    }

    for (int grp = 0; grp < 2; ++grp) {
        const float * xg = xr + grp*128;
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-12f) {
            d_out[grp] = GGML_FP32_TO_FP16(0.0f);
            memset(idx_out + grp*32, 0, 32);
            continue;
        }

        const float d_base = amax / init_div;
        static const float mults[4] = { 0.75f, 0.92f, 1.08f, 1.28f };
        float best_d = d_base;
        float best_err = 1e38f;
        uint8_t best_idx[32];
        memset(best_idx, 0, sizeof(best_idx));

        for (int m = 0; m < 4; ++m) {
            float d = d_base * mults[m];
            for (int it = 0; it < 2; ++it) {
                if (d < 1e-12f) break;
                const float inv_d = 1.0f / d;
                float num = 0.0f;
                float den = 0.0f;
                uint8_t cur_idx[32];
                int8_t cur_w[128];
                for (int c = 0; c < 32; ++c) {
                    const float w_imp = imp_sub[grp*2 + (c >> 4)];
                    const float v4[4] = {
                        xg[4*c + 0] * inv_d,
                        xg[4*c + 1] * inv_d,
                        xg[4*c + 2] * inv_d,
                        xg[4*c + 3] * inv_d,
                    };
                    cur_idx[c] = td_nearest_lut_chunk(v4, lut, lut_size, cur_w + 4*c);
                    for (int j = 0; j < 4; ++j) {
                        const float wf = (float) cur_w[4*c + j];
                        num += w_imp * xg[4*c + j] * wf;
                        den += w_imp * wf * wf;
                    }
                }
                const float d_ls = (den > 1e-12f) ? fabsf(num / den) : d;
                float err = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    const float w_imp = imp_sub[grp*2 + (c >> 4)];
                    for (int j = 0; j < 4; ++j) {
                        const float diff = xg[4*c + j] - d_ls * (float) cur_w[4*c + j];
                        err += w_imp * diff * diff;
                    }
                }
                if (err < best_err) {
                    best_err = err;
                    best_d = d_ls;
                    memcpy(best_idx, cur_idx, 32);
                }
                d = d_ls;
            }
        }

        const ggml_half dh = GGML_FP32_TO_FP16(best_d);
        const float df = GGML_FP16_TO_FP32(dh);
        d_out[grp] = dh;
        if (df > 1e-12f) {
            const float inv_d = 1.0f / df;
            for (int c = 0; c < 32; ++c) {
                const float v4[4] = {
                    xg[4*c + 0] * inv_d,
                    xg[4*c + 1] * inv_d,
                    xg[4*c + 2] * inv_d,
                    xg[4*c + 3] * inv_d,
                };
                int8_t w4[4];
                idx_out[grp*32 + c] = td_nearest_lut_chunk(v4, lut, lut_size, w4);
            }
        } else {
            memcpy(idx_out + grp*32, best_idx, 32);
        }
    }
}

// ============================================================================
// Public Reference Quantizers & Dequantizers (ggml_type_traits)
// ============================================================================

#define DEFINE_TD_HTWIST_FNS(name, block_t, KBITS)                                              \
void quantize_row_##name##_ref(const float * GGML_RESTRICT x, block_t * GGML_RESTRICT y, int64_t k) { \
    GGML_ASSERT(k % QK_TD == 0);                                                                \
    const int64_t nb = k / QK_TD;                                                               \
    for (int64_t i = 0; i < nb; ++i) {                                                          \
        td_quantize_block_htwist(x + i*QK_TD, NULL, (KBITS), y[i].d, y[i].qs, y[i].tw);         \
    }                                                                                           \
}                                                                                               \
void dequantize_row_##name(const block_t * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) { \
    GGML_ASSERT(k % QK_TD == 0);                                                                \
    const int64_t nb = k / QK_TD;                                                               \
    for (int64_t i = 0; i < nb; ++i) {                                                          \
        td_dequantize_block_htwist(x[i].d, x[i].qs, x[i].tw, (KBITS), y + i*QK_TD);             \
    }                                                                                           \
}                                                                                               \
size_t quantize_##name(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,               \
        int64_t nrows, int64_t n_per_row, const float * imatrix) {                              \
    GGML_ASSERT(n_per_row % QK_TD == 0);                                                        \
    const int64_t nb = n_per_row / QK_TD;                                                       \
    block_t * y = (block_t *) dst;                                                              \
    for (int64_t r = 0; r < nrows; ++r) {                                                       \
        const float * row = src + r * n_per_row;                                                \
        for (int64_t b = 0; b < nb; ++b) {                                                      \
            const float * imp = imatrix ? (imatrix + b*QK_TD) : NULL;                           \
            td_quantize_block_htwist(row + b*QK_TD, imp, (KBITS),                               \
                y[r*nb + b].d, y[r*nb + b].qs, y[r*nb + b].tw);                                 \
        }                                                                                       \
    }                                                                                           \
    return (size_t) nrows * (size_t) nb * sizeof(block_t);                                      \
}

DEFINE_TD_HTWIST_FNS(td_h1, block_td_h1, 1)
DEFINE_TD_HTWIST_FNS(td_h2, block_td_h2, 2)
DEFINE_TD_HTWIST_FNS(td_h3, block_td_h3, 3)
DEFINE_TD_HTWIST_FNS(td_h4, block_td_h4, 4)
DEFINE_TD_HTWIST_FNS(td_h5, block_td_h5, 5)

// Twindragon-24 (F24-6): 64 x 6-bit indices packed into 48 bytes (16 x 3 bytes)
void quantize_row_td_f24_ref(const float * GGML_RESTRICT x, block_td_f24 * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t idx[64];
        td_quantize_block_polytope(x + i*QK_TD, NULL, td_f24_lut, 64, 2.0f, y[i].d, idx);
        for (int g = 0; g < 16; ++g) {
            const uint32_t p =  (uint32_t)(idx[4*g + 0] & 63u)
                             | ((uint32_t)(idx[4*g + 1] & 63u) << 6)
                             | ((uint32_t)(idx[4*g + 2] & 63u) << 12)
                             | ((uint32_t)(idx[4*g + 3] & 63u) << 18);
            y[i].qs[3*g + 0] = (uint8_t) ( p        & 0xFFu);
            y[i].qs[3*g + 1] = (uint8_t) ((p >>  8) & 0xFFu);
            y[i].qs[3*g + 2] = (uint8_t) ((p >> 16) & 0xFFu);
        }
    }
}

void dequantize_row_td_f24(const block_td_f24 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    for (int64_t i = 0; i < nb; ++i) {
        const float d0 = GGML_FP16_TO_FP32(x[i].d[0]);
        const float d1 = GGML_FP16_TO_FP32(x[i].d[1]);
        uint8_t idx[64];
        for (int g = 0; g < 16; ++g) {
            const uint32_t p =  (uint32_t) x[i].qs[3*g + 0]
                             | ((uint32_t) x[i].qs[3*g + 1] << 8)
                             | ((uint32_t) x[i].qs[3*g + 2] << 16);
            idx[4*g + 0] = (uint8_t) ( p        & 63u);
            idx[4*g + 1] = (uint8_t) ((p >>  6) & 63u);
            idx[4*g + 2] = (uint8_t) ((p >> 12) & 63u);
            idx[4*g + 3] = (uint8_t) ((p >> 18) & 63u);
        }
        for (int s = 0; s < 4; ++s) {
            const float d = (s < 2) ? d0 : d1;
            float buf[64];
            for (int lc = 0; lc < 16; ++lc) {
                const uint32_t w = td_f24_lut[idx[s*16 + lc]];
                buf[4*lc + 0] = d * (float)(int8_t)( w        & 0xFFu);
                buf[4*lc + 1] = d * (float)(int8_t)((w >>  8) & 0xFFu);
                buf[4*lc + 2] = d * (float)(int8_t)((w >> 16) & 0xFFu);
                buf[4*lc + 3] = d * (float)(int8_t)((w >> 24) & 0xFFu);
            }
            td_rht64_inverse_f32(buf);
            memcpy(y + i*QK_TD + s*64, buf, 64 * sizeof(float));
        }
    }
}

size_t quantize_td_f24(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
        int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_ASSERT(n_per_row % QK_TD == 0);
    const int64_t nb = n_per_row / QK_TD;
    block_td_f24 * y = (block_td_f24 *) dst;
    for (int64_t r = 0; r < nrows; ++r) {
        const float * row = src + r * n_per_row;
        for (int64_t b = 0; b < nb; ++b) {
            const float * imp = imatrix ? (imatrix + b*QK_TD) : NULL;
            uint8_t idx[64];
            td_quantize_block_polytope(row + b*QK_TD, imp, td_f24_lut, 64, 2.0f, y[r*nb + b].d, idx);
            for (int g = 0; g < 16; ++g) {
                const uint32_t p =  (uint32_t)(idx[4*g + 0] & 63u)
                                 | ((uint32_t)(idx[4*g + 1] & 63u) << 6)
                                 | ((uint32_t)(idx[4*g + 2] & 63u) << 12)
                                 | ((uint32_t)(idx[4*g + 3] & 63u) << 18);
                y[r*nb + b].qs[3*g + 0] = (uint8_t) ( p        & 0xFFu);
                y[r*nb + b].qs[3*g + 1] = (uint8_t) ((p >>  8) & 0xFFu);
                y[r*nb + b].qs[3*g + 2] = (uint8_t) ((p >> 16) & 0xFFu);
            }
        }
    }
    return (size_t) nrows * (size_t) nb * sizeof(block_td_f24);
}

// Twindragon-600 (F600-8): 64 x 8-bit indices into td_f600_lut[256]
void quantize_row_td_f600_ref(const float * GGML_RESTRICT x, block_td_f600 * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    for (int64_t i = 0; i < nb; ++i) {
        td_quantize_block_polytope(x + i*QK_TD, NULL, td_f600_lut, 256, 26.0f, y[i].d, y[i].qs);
    }
}

void dequantize_row_td_f600(const block_td_f600 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    for (int64_t i = 0; i < nb; ++i) {
        const float d0 = GGML_FP16_TO_FP32(x[i].d[0]);
        const float d1 = GGML_FP16_TO_FP32(x[i].d[1]);
        for (int s = 0; s < 4; ++s) {
            const float d = (s < 2) ? d0 : d1;
            float buf[64];
            for (int lc = 0; lc < 16; ++lc) {
                const uint32_t w = td_f600_lut[x[i].qs[s*16 + lc]];
                buf[4*lc + 0] = d * (float)(int8_t)( w        & 0xFFu);
                buf[4*lc + 1] = d * (float)(int8_t)((w >>  8) & 0xFFu);
                buf[4*lc + 2] = d * (float)(int8_t)((w >> 16) & 0xFFu);
                buf[4*lc + 3] = d * (float)(int8_t)((w >> 24) & 0xFFu);
            }
            td_rht64_inverse_f32(buf);
            memcpy(y + i*QK_TD + s*64, buf, 64 * sizeof(float));
        }
    }
}

size_t quantize_td_f600(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
        int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_ASSERT(n_per_row % QK_TD == 0);
    const int64_t nb = n_per_row / QK_TD;
    block_td_f600 * y = (block_td_f600 *) dst;
    for (int64_t r = 0; r < nrows; ++r) {
        const float * row = src + r * n_per_row;
        for (int64_t b = 0; b < nb; ++b) {
            const float * imp = imatrix ? (imatrix + b*QK_TD) : NULL;
            td_quantize_block_polytope(row + b*QK_TD, imp, td_f600_lut, 256, 26.0f,
                y[r*nb + b].d, y[r*nb + b].qs);
        }
    }
    return (size_t) nrows * (size_t) nb * sizeof(block_td_f600);
}

// Twindragon activation quantization width (63 or 127; default 127)
#if defined(_MSC_VER)
static volatile long g_td_activation_qmax = 127;

void ggml_td_set_activation_qmax(uint32_t qmax) {
    GGML_ASSERT(qmax == 63u || qmax == 127u);
    InterlockedExchange(&g_td_activation_qmax, (long) qmax);
}

uint32_t ggml_td_get_activation_qmax(void) {
    return (uint32_t) InterlockedCompareExchange(&g_td_activation_qmax, 0, 0);
}
#else
static _Atomic uint32_t g_td_activation_qmax = 127u;

void ggml_td_set_activation_qmax(uint32_t qmax) {
    GGML_ASSERT(qmax == 63u || qmax == 127u);
    __atomic_store_n(&g_td_activation_qmax, qmax, __ATOMIC_RELEASE);
}

uint32_t ggml_td_get_activation_qmax(void) {
    return __atomic_load_n(&g_td_activation_qmax, __ATOMIC_ACQUIRE);
}
#endif

// ============================================================================
// E-Twist (E8-glued pairs): Td-e2 & Td-e3
// ============================================================================

static inline void td_etwist_pack(const uint32_t p[32], uint8_t * qs, int t) {
    if (t == 2) {
        memset(qs, 0, 80);
        for (int m = 0; m < 32; ++m) {
            const int bit = 20*m;
            const uint32_t w = p[m] << (bit & 7);
            qs[bit/8 + 0] |= (uint8_t)  w;
            qs[bit/8 + 1] |= (uint8_t) (w >> 8);
            qs[bit/8 + 2] |= (uint8_t) (w >> 16);
        }
    } else {
        for (int m = 0; m < 32; ++m) {
            qs[3*m + 0] = (uint8_t)  p[m];
            qs[3*m + 1] = (uint8_t) (p[m] >> 8);
            qs[3*m + 2] = (uint8_t) (p[m] >> 16);
        }
    }
}

// Distinct codewords sharing a first tail digit d0, sorted by norm
typedef struct {
    int       n;
    double  * norm;
    double  * vec;  // 4 per entry
    uint32_t* code; // h | (tail digits above d0) << 8
} td_etwist_table;

typedef struct { double norm; int ord; double v[4]; uint32_t code; } td_etwist_entry;

static td_etwist_table * td_etwist_tables[2]; // [t - 2][d0]

static int td_etwist_cmp(const void * a, const void * b) {
    const td_etwist_entry * x = (const td_etwist_entry *) a;
    const td_etwist_entry * y = (const td_etwist_entry *) b;
    if (x->norm != y->norm) return x->norm < y->norm ? -1 : 1;
    return x->ord < y->ord ? -1 : 1;
}

static const td_etwist_table * td_etwist_get_tables(int t) {
    ggml_critical_section_start();
    if (td_etwist_tables[t - 2] == NULL) {
        td_etwist_table * tabs = (td_etwist_table *) calloc(4, sizeof(td_etwist_table));
        const int n_hi  = t == 2 ? 4 : 16;
        const int n_max = 120 * n_hi;
        td_etwist_entry * e = (td_etwist_entry *) malloc(n_max * sizeof(td_etwist_entry));
        uint32_t     * key = (uint32_t *)       malloc(n_max * sizeof(uint32_t));
        GGML_ASSERT(tabs && e && key);
        for (uint32_t d0 = 0; d0 < 4; ++d0) {
            int n = 0;
            for (uint32_t h = 0; h < 120; ++h) {
                for (uint32_t hi = 0; hi < (uint32_t) n_hi; ++hi) {
                    const uint32_t w = td_etwist_decode(h | (d0 << 14) | (hi << 16), 0, t);
                    bool seen = false;
                    for (int i = 0; i < n && !seen; ++i) seen = key[i] == w; // the first code for a vector wins
                    if (seen) continue;
                    key[n] = w;
                    double s = 0.0;
                    for (int i = 0; i < 4; ++i) {
                        e[n].v[i] = (double) (int8_t) (w >> (8*i));
                        s += e[n].v[i] * e[n].v[i];
                    }
                    e[n].norm = sqrt(s);
                    e[n].ord  = n;
                    e[n].code = h | (hi << 8);
                    n++;
                }
            }
            qsort(e, n, sizeof(e[0]), td_etwist_cmp);
            td_etwist_table * tab = &tabs[d0];
            tab->n    = n;
            tab->norm = (double *)   malloc(n * sizeof(double));
            tab->vec  = (double *)   malloc(n * 4 * sizeof(double));
            tab->code = (uint32_t *) malloc(n * sizeof(uint32_t));
            GGML_ASSERT(tab->norm && tab->vec && tab->code);
            for (int i = 0; i < n; ++i) {
                tab->norm[i] = e[i].norm;
                memcpy(tab->vec + 4*i, e[i].v, sizeof(e[i].v));
                tab->code[i] = e[i].code;
            }
        }
        free(e);
        free(key);
        td_etwist_tables[t - 2] = tabs;
    }
    const td_etwist_table * res = td_etwist_tables[t - 2];
    ggml_critical_section_end();
    return res;
}

static inline double td_etwist_dist(const double t[4], const double * v) {
    const double d0 = t[0] - v[0], d1 = t[1] - v[1], d2 = t[2] - v[2], d3 = t[3] - v[3];
    return d0*d0 + d1*d1 + d2*d2 + d3*d3;
}

static int td_etwist_nearest(const td_etwist_table * tab, const double t[4], double * cost) {
    const double tn = sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2] + t[3]*t[3]);
    const int n = tab->n;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (tab->norm[m] < tn) lo = m + 1; else hi = m;
    }
    int    best = lo < n ? lo : n - 1;
    double bc   = td_etwist_dist(t, tab->vec + 4*best);
    for (int r = lo; r < n; ++r) {
        const double d = tab->norm[r] - tn;
        if (d*d > bc) break;
        const double c = td_etwist_dist(t, tab->vec + 4*r);
        if (c < bc) { bc = c; best = r; }
    }
    for (int l = lo; l > 0; ) {
        l--;
        const double d = tn - tab->norm[l];
        if (d*d > bc) break;
        const double c = td_etwist_dist(t, tab->vec + 4*l);
        if (c < bc) { bc = c; best = l; }
    }
    *cost = bc;
    return best;
}

// Nearest glued pair: both chunks share d0, or one or both are zero
static uint32_t td_etwist_quantize_pair(const td_etwist_table * tabs, const double t[8], double q[8], double * cost) {
    const uint32_t zero = 120u;
    double za = 0.0, zb = 0.0;
    for (int i = 0; i < 4; ++i) { za += t[i]*t[i]; zb += t[4 + i]*t[4 + i]; }

    double best = za + zb;
    int ga = -1, gb = -1, ia = 0, ib = 0;             // chosen table (-1: zero) and entry
    double ca_any = za, cb_any = zb;
    int ga_any = -1, gb_any = -1, ia_any = 0, ib_any = 0;
    for (int g = 0; g < 4; ++g) {
        double ca, cb;
        const int a = td_etwist_nearest(&tabs[g], t,     &ca);
        const int b = td_etwist_nearest(&tabs[g], t + 4, &cb);
        if (ca < ca_any) { ca_any = ca; ga_any = g; ia_any = a; }
        if (cb < cb_any) { cb_any = cb; gb_any = g; ib_any = b; }
        if (ca + cb < best) { best = ca + cb; ga = gb = g; ia = a; ib = b; }
    }
    if (za + cb_any < best) { best = za + cb_any; ga = -1; gb = gb_any; ib = ib_any; }
    if (ca_any + zb < best) { best = ca_any + zb; gb = -1; ga = ga_any; ia = ia_any; }

    const uint32_t a = ga < 0 ? zero : tabs[ga].code[ia];
    const uint32_t b = gb < 0 ? zero : tabs[gb].code[ib];
    for (int i = 0; i < 4; ++i) {
        q[i]     = ga < 0 ? 0.0 : tabs[ga].vec[4*ia + i];
        q[4 + i] = gb < 0 ? 0.0 : tabs[gb].vec[4*ib + i];
    }
    *cost = best;
    const uint32_t d0 = ga >= 0 ? (uint32_t) ga : gb >= 0 ? (uint32_t) gb : 0u;
    // tail digits above d0: 2 bits per chunk in e2, 4 in e3; the caller places them
    return (a & 0x7Fu) | ((b & 0x7Fu) << 7) | (d0 << 14) | ((a >> 8) << 16) | ((b >> 8) << 20);
}

static void td_quantize_block_etwist(const float * GGML_RESTRICT x, int t, ggml_half d_out[2], uint8_t * qs) {
    const td_etwist_table * tabs = td_etwist_get_tables(t);
    double xr[QK_TD];
    for (int s = 0; s < 4; ++s) {
        td_rht64_forward_f64(x + s*64, xr + s*64);
    }

    uint32_t p[32];
    for (int grp = 0; grp < 2; ++grp) {
        const double * xg = xr + grp*128;
        double sum2 = 0.0;
        for (int i = 0; i < 128; ++i) sum2 += xg[i] * xg[i];
        const double rms = sqrt(sum2 / 128.0);

        double scale = 0.0;
        double v[8], q[8], cost;
        if (!(rms < 1e-18)) {
            // power-of-two search, then two least-squares refinements
            const int e0 = (int) round(log2(rms));
            int    best_e = e0;
            double best   = INFINITY;
            for (int de = -7; de <= 1; ++de) {
                const double sc = ldexp(1.0, e0 + de), inv_s = 1.0 / sc, s2 = sc * sc;
                double total = 0.0;
                for (int m = 0; m < 16; ++m) {
                    for (int i = 0; i < 8; ++i) v[i] = xg[8*m + i] * inv_s;
                    td_etwist_quantize_pair(tabs, v, q, &cost);
                    total += cost * s2;
                }
                if (total < best) { best = total; best_e = e0 + de; }
            }
            scale = ldexp(1.0, best_e);
            for (int it = 0; it < 2; ++it) {
                const double inv_s = 1.0 / scale;
                double num = 0.0, den = 0.0;
                for (int m = 0; m < 16; ++m) {
                    for (int i = 0; i < 8; ++i) v[i] = xg[8*m + i] * inv_s;
                    td_etwist_quantize_pair(tabs, v, q, &cost);
                    for (int i = 0; i < 4; ++i) {
                        num += xg[8*m + i] * q[i];
                        den += q[i] * q[i];
                        num += xg[8*m + 4 + i] * q[4 + i];
                        den += q[4 + i] * q[4 + i];
                    }
                }
                if (den > 1e-18 && num > 0.0) scale = num / den;
            }
        }

        d_out[grp] = GGML_FP32_TO_FP16((float) scale);
        const double inv_s = scale > 0.0 ? 1.0 / scale : 0.0;
        for (int m = 0; m < 16; ++m) {
            for (int i = 0; i < 8; ++i) v[i] = xg[8*m + i] * inv_s;
            const uint32_t c = td_etwist_quantize_pair(tabs, v, q, &cost);
            p[grp*16 + m] = t == 2 ? ((c & 0x3FFFFu) | (((c >> 20) & 3u) << 18)) : c;
        }
    }
    td_etwist_pack(p, qs, t);
}

static void td_dequantize_block_etwist(const ggml_half d_in[2], const uint8_t * qs, int t, float * GGML_RESTRICT y) {
    uint32_t p[32];
    td_etwist_unpack(qs, p, t);
    for (int s = 0; s < 4; ++s) {
        const float d = GGML_FP16_TO_FP32(d_in[s >> 1]);
        float buf[64];
        for (int lc = 0; lc < 16; ++lc) {
            const uint32_t w = td_etwist_decode(p[8*s + lc/2], lc & 1, t);
            for (int i = 0; i < 4; ++i) buf[4*lc + i] = d * (float) (int8_t) (w >> (8*i));
        }
        td_rht64_inverse_f32(buf);
        memcpy(y + s*64, buf, sizeof(buf));
    }
}

#define DEFINE_TD_ETWIST_FNS(name, block_t, T)                                                   \
void quantize_row_##name##_ref(const float * GGML_RESTRICT x, block_t * GGML_RESTRICT y, int64_t k) { \
    GGML_ASSERT(k % QK_TD == 0);                                                                \
    for (int64_t i = 0; i < k / QK_TD; ++i) {                                                   \
        td_quantize_block_etwist(x + i*QK_TD, (T), y[i].d, y[i].qs);                             \
    }                                                                                           \
}                                                                                               \
void dequantize_row_##name(const block_t * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) { \
    GGML_ASSERT(k % QK_TD == 0);                                                                \
    for (int64_t i = 0; i < k / QK_TD; ++i) {                                                   \
        td_dequantize_block_etwist(x[i].d, x[i].qs, (T), y + i*QK_TD);                           \
    }                                                                                           \
}                                                                                               \
size_t quantize_##name(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,               \
        int64_t nrows, int64_t n_per_row, const float * imatrix) {                              \
    GGML_ASSERT(n_per_row % QK_TD == 0);                                                        \
    (void) imatrix; /* the E-Twist scale search is unweighted, in both engines */                \
    quantize_row_##name##_ref(src, (block_t *) dst, nrows * n_per_row);                         \
    return (size_t) nrows * (size_t) (n_per_row / QK_TD) * sizeof(block_t);                     \
}

DEFINE_TD_ETWIST_FNS(td_e2, block_td_e2, 2)
DEFINE_TD_ETWIST_FNS(td_e3, block_td_e3, 3)

// Companion rotated INT8 activation block (Q8_RHT64)
void quantize_row_q8_rht64_ref(const float * GGML_RESTRICT x, block_q8_rht64 * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    const int qmax = (int) ggml_td_get_activation_qmax();
    const float inv_qmax = 1.0f / (float) qmax;
    for (int64_t i = 0; i < nb; ++i) {
        float xr[QK_TD];
        float xt[QK_TD];
        for (int s = 0; s < 4; ++s) {
            td_rht64_forward_f32(x + i*QK_TD + s*64, xr + s*64);
        }
        for (int j = 0; j < QK_TD; j += 2) {
            const float y0 = xr[j + 0];
            const float y1 = xr[j + 1];
            xt[j + 0] = -y0 - y1;
            xt[j + 1] =  y0 - y1;
        }
        for (int grp = 0; grp < 2; ++grp) {
            const float * xg = xr + grp*128;
            const float * tg = xt + grp*128;
            float amax = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const float a = fabsf(xg[j]);
                const float b = fabsf(tg[j]);
                if (a > amax) amax = a;
                if (b > amax) amax = b;
            }
            const float d = amax * inv_qmax;
            const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            y[i].d[grp] = d;
            for (int j = 0; j < 128; ++j) {
                int q = (int) lrintf(xg[j] * id);
                if (q < -qmax) q = -qmax;
                if (q >  qmax) q =  qmax;
                y[i].qs[grp*128 + j] = (int8_t) q;

                int qt = (int) lrintf(tg[j] * id);
                if (qt < -qmax) qt = -qmax;
                if (qt >  qmax) qt =  qmax;
                y[i].qt[grp*128 + j] = (int8_t) qt;
            }
        }
    }
}

void dequantize_row_q8_rht64(const block_q8_rht64 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    GGML_ASSERT(k % QK_TD == 0);
    const int64_t nb = k / QK_TD;
    for (int64_t i = 0; i < nb; ++i) {
        for (int s = 0; s < 4; ++s) {
            const float d = x[i].d[s >> 1];
            float buf[64];
            for (int j = 0; j < 64; ++j) {
                buf[j] = d * (float) x[i].qs[s*64 + j];
            }
            td_rht64_inverse_f32(buf);
            memcpy(y + i*QK_TD + s*64, buf, 64 * sizeof(float));
        }
    }
}

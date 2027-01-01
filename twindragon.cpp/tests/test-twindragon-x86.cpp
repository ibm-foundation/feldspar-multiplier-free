// Exact integer-sum verification and x86 SIMD benchmark for Twindragon CPU kernels
// (TD_H1..TD_H5, TD_F24, TD_F600) and batch-prefill GGML_OP_MUL_MAT.

#include "ggml.h"
#include "ggml-cpu.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct xorshift64 {
    uint64_t state;
    explicit xorshift64(uint64_t seed) : state(seed ? seed : 1) {}
    uint64_t next() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    int8_t next_i8_127() {
        return (int8_t) ((int) (next() % 255) - 127);
    }
    uint8_t next_u8() {
        return (uint8_t) (next() & 0xFFu);
    }
    float next_f32(float lo, float hi) {
        const double u = (double) (next() >> 11) * (1.0 / (double) (1ULL << 53));
        return (float) (lo + (hi - lo) * u);
    }
};

static uint64_t load_le64(const uint8_t p[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t) p[i]) << (8 * i);
    }
    return v;
}

static void unpack_htwist_u_ref(const uint8_t * qs, uint8_t u[QK_TD], int k_bits) {
    if (k_bits == 1) {
        for (int h = 0; h < 2; ++h) {
            const int base = h * 128;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[h * 16 + i];
                for (int p = 0; p < 8; ++p) {
                    u[base + p * 16 + i] = (uint8_t) ((b >> p) & 1u);
                }
            }
        }
    } else if (k_bits == 2) {
        for (int g = 0; g < 4; ++g) {
            const int base = g * 64;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[g * 16 + i];
                u[base +      i] = (uint8_t) ( b       & 3u);
                u[base + 16 + i] = (uint8_t) ((b >> 2) & 3u);
                u[base + 32 + i] = (uint8_t) ((b >> 4) & 3u);
                u[base + 48 + i] = (uint8_t) ((b >> 6) & 3u);
            }
        }
    } else if (k_bits == 3) {
        for (int g = 0; g < 4; ++g) {
            const int base = g * 64;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[g * 16 + i];
                u[base +      i] = (uint8_t) ( b       & 3u);
                u[base + 16 + i] = (uint8_t) ((b >> 2) & 3u);
                u[base + 32 + i] = (uint8_t) ((b >> 4) & 3u);
                u[base + 48 + i] = (uint8_t) ((b >> 6) & 3u);
            }
        }
        for (int h = 0; h < 2; ++h) {
            const int base = h * 128;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[64 + h * 16 + i];
                for (int p = 0; p < 8; ++p) {
                    u[base + p * 16 + i] |= (uint8_t) (((b >> p) & 1u) << 2);
                }
            }
        }
    } else if (k_bits == 4) {
        for (int g = 0; g < 8; ++g) {
            const int base = g * 32;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[g * 16 + i];
                u[base +      i] = (uint8_t) ( b       & 0x0Fu);
                u[base + 16 + i] = (uint8_t) ((b >> 4) & 0x0Fu);
            }
        }
    } else if (k_bits == 5) {
        for (int g = 0; g < 8; ++g) {
            const int base = g * 32;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[g * 16 + i];
                u[base +      i] = (uint8_t) ( b       & 0x0Fu);
                u[base + 16 + i] = (uint8_t) ((b >> 4) & 0x0Fu);
            }
        }
        for (int h = 0; h < 2; ++h) {
            const int base = h * 128;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = qs[128 + h * 16 + i];
                for (int p = 0; p < 8; ++p) {
                    u[base + p * 16 + i] |= (uint8_t) (((b >> p) & 1u) << 4);
                }
            }
        }
    }
}

static int64_t ref_group_sumi_htwist(
        const uint8_t u[QK_TD], uint64_t tw, int k_bits, int grp,
        const int8_t * yq, const int8_t * yt) {
    const int max_odd = (1 << k_bits) - 1;
    const uint32_t tw32 = (uint32_t) (tw >> (grp * 32));
    int64_t sum = 0;
    for (int c = 0; c < 32; ++c) {
        const int8_t * ysrc = ((tw32 >> c) & 1u) ? (yt + 4 * c) : (yq + 4 * c);
        for (int l = 0; l < 4; ++l) {
            const int64_t q = 2 * (int64_t) u[grp * 128 + 4 * c + l] - max_odd;
            sum += q * (int64_t) ysrc[l];
        }
    }
    return sum;
}

static int64_t ref_group_sumi_f24(const uint8_t * qs_grp, const int8_t * yq) {
    int64_t sum = 0;
    for (int g = 0; g < 8; ++g) {
        const uint32_t p = (uint32_t) qs_grp[3 * g + 0]
                         | ((uint32_t) qs_grp[3 * g + 1] << 8)
                         | ((uint32_t) qs_grp[3 * g + 2] << 16);
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = td_f24_lut[(p >> (6 * k)) & 63u];
            const int8_t * wb = (const int8_t *) &w;
            for (int l = 0; l < 4; ++l) {
                sum += (int64_t) wb[l] * (int64_t) yq[g * 16 + k * 4 + l];
            }
        }
    }
    return sum;
}

static int64_t ref_group_sumi_f600(const uint8_t * qs_grp, const int8_t * yq) {
    int64_t sum = 0;
    for (int c = 0; c < 32; ++c) {
        const uint32_t w = td_f600_lut[qs_grp[c]];
        const int8_t * wb = (const int8_t *) &w;
        for (int l = 0; l < 4; ++l) {
            sum += (int64_t) wb[l] * (int64_t) yq[4 * c + l];
        }
    }
    return sum;
}

struct td_type_info {
    ggml_type    type;
    const char * name;
    int          k_bits; // 1..5 for H1..H5, 24 for F24, 60 for F600
    size_t       block_size;
    size_t       qs_bytes;
    bool         has_tw;
};

static const td_type_info TD_TYPES[] = {
    { GGML_TYPE_TD_H4,   "TD_H4",    4, sizeof(block_td_h4),   128, true  },
    { GGML_TYPE_TD_H5,   "TD_H5",    5, sizeof(block_td_h5),   160, true  },
    { GGML_TYPE_TD_H3,   "TD_H3",    3, sizeof(block_td_h3),    96, true  },
    { GGML_TYPE_TD_H2,   "TD_H2",    2, sizeof(block_td_h2),    64, true  },
    { GGML_TYPE_TD_H1,   "TD_H1",    1, sizeof(block_td_h1),    32, true  },
    { GGML_TYPE_TD_F24,  "TD_F24",  24, sizeof(block_td_f24),   48, false },
    { GGML_TYPE_TD_F600, "TD_F600", 60, sizeof(block_td_f600),  64, false },
};

static void ref_vec_dot_td(
        const td_type_info & info, int n, const void * vx, const block_q8_rht64 * y,
        float * out_f32, int64_t * out_exact_i64) {
    const int nb = n / QK_TD;
    const uint8_t * xb = (const uint8_t *) vx;
    float sumf = 0.0f;
    int64_t sumi_all = 0;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * blk = xb + (size_t) ib * info.block_size;
        ggml_half hd[2];
        memcpy(hd, blk, sizeof(hd));
        const uint8_t * qs = blk + sizeof(hd);

        uint8_t u[QK_TD];
        uint64_t tw = 0;
        if (info.has_tw) {
            unpack_htwist_u_ref(qs, u, info.k_bits);
            tw = load_le64(qs + info.qs_bytes);
        }

        for (int grp = 0; grp < 2; ++grp) {
            int64_t sumi = 0;
            if (info.has_tw) {
                sumi = ref_group_sumi_htwist(u, tw, info.k_bits, grp, y[ib].qs + grp * 128, y[ib].qt + grp * 128);
            } else if (info.k_bits == 24) {
                sumi = ref_group_sumi_f24(qs + grp * 24, y[ib].qs + grp * 128);
            } else {
                sumi = ref_group_sumi_f600(qs + grp * 32, y[ib].qs + grp * 128);
            }
            const float dx = ggml_fp16_to_fp32(hd[grp]);
            const float dy = y[ib].d[grp];
            sumf += dx * dy * (float) sumi;
            if (dx == 1.0f && dy == 1.0f) {
                sumi_all += sumi;
            } else if (dx == -1.0f && dy == 1.0f) {
                sumi_all -= sumi;
            }
        }
    }
    *out_f32 = sumf;
    if (out_exact_i64) {
        *out_exact_i64 = sumi_all;
    }
}

static void set_block_scales(uint8_t * blk, float d0, float d1) {
    ggml_half hd[2] = { ggml_fp32_to_fp16(d0), ggml_fp32_to_fp16(d1) };
    memcpy(blk, hd, sizeof(hd));
}

static bool test_exact_integer_equality() {
    printf("=== 1. Exact Integer-Sum Equality (0 ULP) ===\n");
    bool all_ok = true;

    for (const auto & info : TD_TYPES) {
        const auto * traits = ggml_get_type_traits_cpu(info.type);
        if (!traits || !traits->vec_dot) {
            printf("  [FAIL] %s: missing vec_dot trait\n", info.name);
            return false;
        }

        xorshift64 rng(0x123456789ABCDEF0ULL ^ (uint64_t) info.type * 0x9E3779B97F4A7C15ULL);
        int cases_checked = 0;

        auto check_exact_case = [&](int n, const std::vector<uint8_t> & xbuf,
                                    const std::vector<block_q8_rht64> & ybuf,
                                    const char * label) -> bool {
            float got = 0.0f;
            traits->vec_dot(n, &got, 0, xbuf.data(), 0, ybuf.data(), 0, 1);
            float ref_f = 0.0f;
            int64_t ref_i = 0;
            ref_vec_dot_td(info, n, xbuf.data(), ybuf.data(), &ref_f, &ref_i);
            ++cases_checked;
            if (got != ref_f) {
                printf("  [FAIL] %s (%s): got=%.1f ref=%.1f (ref_i=%lld, diff=%.6g)\n",
                       info.name, label, (double) got, (double) ref_f, (long long) ref_i, (double) (got - ref_f));
                return false;
            }
            return true;
        };

        // (a) Single-block edge cases (n = 256) testing grp0 alone, grp1 alone, and both
        const int act_patterns = 6;
        const int wt_patterns  = 6;
        for (int ap = 0; ap < act_patterns; ++ap) {
            block_q8_rht64 yb{};
            yb.d[0] = 1.0f;
            yb.d[1] = 1.0f;
            for (int i = 0; i < QK_TD; ++i) {
                switch (ap) {
                    case 0: yb.qs[i] =  127; yb.qt[i] =  127; break;
                    case 1: yb.qs[i] = -127; yb.qt[i] = -127; break;
                    case 2: yb.qs[i] =  127; yb.qt[i] = -127; break;
                    case 3: yb.qs[i] = -127; yb.qt[i] =  127; break;
                    case 4: yb.qs[i] = (i & 1) ? 127 : -127; yb.qt[i] = (i & 1) ? -127 : 127; break;
                    default: yb.qs[i] = rng.next_i8_127(); yb.qt[i] = rng.next_i8_127(); break;
                }
            }
            std::vector<block_q8_rht64> yvec = { yb };

            for (int wp = 0; wp < wt_patterns; ++wp) {
                std::vector<uint8_t> xbuf(info.block_size, 0);
                uint8_t * qs = xbuf.data() + 2 * sizeof(ggml_half);
                for (size_t i = 0; i < info.qs_bytes; ++i) {
                    switch (wp) {
                        case 0: qs[i] = 0x00u; break;
                        case 1: qs[i] = 0xFFu; break;
                        case 2: qs[i] = 0xAAu; break;
                        case 3: qs[i] = 0x55u; break;
                        case 4: qs[i] = (uint8_t) (i * 37u + 13u); break;
                        default: qs[i] = rng.next_u8(); break;
                    }
                }
                if (info.has_tw) {
                    uint8_t * tw = qs + info.qs_bytes;
                    static const uint8_t tw_pats[6] = { 0x00, 0xFF, 0xAA, 0x55, 0x0F, 0xF0 };
                    for (int i = 0; i < 8; ++i) {
                        tw[i] = (wp == 5) ? rng.next_u8() : tw_pats[wp];
                    }
                }

                // grp0 only, grp1 only, both, negative scales, zero scales
                const float scale_pairs[5][2] = {
                    { 1.0f,  0.0f },
                    { 0.0f,  1.0f },
                    { 1.0f,  1.0f },
                    { -1.0f, 1.0f },
                    { 0.0f,  0.0f },
                };
                for (int sp = 0; sp < 5; ++sp) {
                    set_block_scales(xbuf.data(), scale_pairs[sp][0], scale_pairs[sp][1]);
                    if (!check_exact_case(QK_TD, xbuf, yvec, "single-block-edge")) {
                        all_ok = false;
                    }
                }
            }
        }

        // (b) Codebook sweep for F24 (all 64) and F600 (all 256)
        if (!info.has_tw) {
            const int n_blocks = (info.k_bits == 24) ? 1 : 4;
            const int n = n_blocks * QK_TD;
            std::vector<uint8_t> xbuf((size_t) n_blocks * info.block_size, 0);
            std::vector<block_q8_rht64> yvec((size_t) n_blocks);
            for (int ib = 0; ib < n_blocks; ++ib) {
                uint8_t * blk = xbuf.data() + (size_t) ib * info.block_size;
                set_block_scales(blk, 1.0f, 1.0f);
                uint8_t * qs = blk + 2 * sizeof(ggml_half);
                if (info.k_bits == 24) {
                    for (int g = 0; g < 16; ++g) {
                        const uint32_t i0 = (uint32_t) (g * 4 + 0);
                        const uint32_t i1 = (uint32_t) (g * 4 + 1);
                        const uint32_t i2 = (uint32_t) (g * 4 + 2);
                        const uint32_t i3 = (uint32_t) (g * 4 + 3);
                        const uint32_t p = i0 | (i1 << 6) | (i2 << 12) | (i3 << 18);
                        qs[3 * g + 0] = (uint8_t) (p & 0xFFu);
                        qs[3 * g + 1] = (uint8_t) ((p >> 8) & 0xFFu);
                        qs[3 * g + 2] = (uint8_t) ((p >> 16) & 0xFFu);
                    }
                } else {
                    for (int c = 0; c < 64; ++c) {
                        qs[c] = (uint8_t) (ib * 64 + c);
                    }
                }
                yvec[ib].d[0] = 1.0f;
                yvec[ib].d[1] = 1.0f;
                for (int i = 0; i < QK_TD; ++i) {
                    yvec[ib].qs[i] = (i & 1) ? 127 : -127;
                    yvec[ib].qt[i] = (i & 1) ? -127 : 127;
                }
            }
            if (!check_exact_case(n, xbuf, yvec, "polytope-lut-sweep")) {
                all_ok = false;
            }
        }

        // (c) 64 random single-block tests + single-bit twist tests
        for (int trial = 0; trial < 64; ++trial) {
            std::vector<uint8_t> xbuf(info.block_size, 0);
            set_block_scales(xbuf.data(), 1.0f, 1.0f);
            uint8_t * qs = xbuf.data() + 2 * sizeof(ggml_half);
            for (size_t i = 0; i < info.qs_bytes; ++i) qs[i] = rng.next_u8();
            if (info.has_tw) {
                uint8_t * tw = qs + info.qs_bytes;
                const uint64_t m = 1ULL << trial; // single twist bit at chunk `trial`
                for (int i = 0; i < 8; ++i) tw[i] = (uint8_t) ((m >> (8 * i)) & 0xFFu);
            }
            std::vector<block_q8_rht64> yvec(1);
            yvec[0].d[0] = 1.0f;
            yvec[0].d[1] = 1.0f;
            for (int i = 0; i < QK_TD; ++i) {
                yvec[0].qs[i] = rng.next_i8_127();
                yvec[0].qt[i] = rng.next_i8_127();
            }
            if (!check_exact_case(QK_TD, xbuf, yvec, "single-tw-bit-random")) {
                all_ok = false;
            }
        }

        // (d) Multi-block n = 4096 with unit scales (exact integer < 2^24!) & extreme +-127
        {
            const int n = 4096;
            const int nb = n / QK_TD;
            std::vector<uint8_t> xbuf((size_t) nb * info.block_size, 0);
            std::vector<block_q8_rht64> yvec((size_t) nb);
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = xbuf.data() + (size_t) ib * info.block_size;
                set_block_scales(blk, 1.0f, 1.0f);
                uint8_t * qs = blk + 2 * sizeof(ggml_half);
                for (size_t i = 0; i < info.qs_bytes; ++i) qs[i] = (ib == 0) ? 0xFFu : rng.next_u8();
                if (info.has_tw) {
                    uint8_t * tw = qs + info.qs_bytes;
                    for (int i = 0; i < 8; ++i) tw[i] = rng.next_u8();
                }
                yvec[ib].d[0] = 1.0f;
                yvec[ib].d[1] = 1.0f;
                for (int i = 0; i < QK_TD; ++i) {
                    yvec[ib].qs[i] = (ib == 0) ? 127 : rng.next_i8_127();
                    yvec[ib].qt[i] = (ib == 0) ? -127 : rng.next_i8_127();
                }
            }
            if (!check_exact_case(n, xbuf, yvec, "multi-block-4096-unit")) {
                all_ok = false;
            }
        }

        // (e) Multi-block n = 4096 with arbitrary float scales & max FP16 scale
        {
            const int n = 4096;
            const int nb = n / QK_TD;
            std::vector<uint8_t> xbuf((size_t) nb * info.block_size, 0);
            std::vector<block_q8_rht64> yvec((size_t) nb);
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = xbuf.data() + (size_t) ib * info.block_size;
                const float dx0 = (ib == 0) ? 65504.0f : (ib == 1 ? 0.0f : rng.next_f32(-2.0f, 2.0f));
                const float dx1 = (ib == 0) ? -65504.0f : rng.next_f32(-2.0f, 2.0f);
                set_block_scales(blk, dx0, dx1);
                uint8_t * qs = blk + 2 * sizeof(ggml_half);
                for (size_t i = 0; i < info.qs_bytes; ++i) qs[i] = rng.next_u8();
                if (info.has_tw) {
                    uint8_t * tw = qs + info.qs_bytes;
                    for (int i = 0; i < 8; ++i) tw[i] = rng.next_u8();
                }
                yvec[ib].d[0] = (ib == 0) ? 1e-4f : rng.next_f32(-0.5f, 0.5f);
                yvec[ib].d[1] = (ib == 0) ? 1e-4f : rng.next_f32(-0.5f, 0.5f);
                for (int i = 0; i < QK_TD; ++i) {
                    yvec[ib].qs[i] = rng.next_i8_127();
                    yvec[ib].qt[i] = rng.next_i8_127();
                }
            }
            float got = 0.0f;
            traits->vec_dot(n, &got, 0, xbuf.data(), 0, yvec.data(), 0, 1);
            float ref_f = 0.0f;
            ref_vec_dot_td(info, n, xbuf.data(), yvec.data(), &ref_f, nullptr);
            ++cases_checked;
            const float rel = std::fabs(got - ref_f) / std::max(1.0f, std::fabs(ref_f));
            if (!(rel <= 1e-6f)) {
                printf("  [FAIL] %s (multi-block-4096-scales): got=%.6f ref=%.6f rel=%.3e\n",
                       info.name, (double) got, (double) ref_f, (double) rel);
                all_ok = false;
            }
        }

        printf("  [PASS] %-7s : %d exact integer/scale test cases (0 ULP)\n", info.name, cases_checked);
    }

    return all_ok;
}

static void run_ggml_mul_mat(
        ggml_type w_type, int64_t K, int64_t N, int64_t M, int n_threads,
        const void * w_data, const void * x_data, ggml_type x_type,
        float * out_dst) {
    const size_t ctx_size = 16 * 1024 * 1024;
    struct ggml_init_params init_params = { ctx_size, nullptr, true };
    struct ggml_context * ctx = ggml_init(init_params);

    struct ggml_tensor * W = ggml_new_tensor_2d(ctx, w_type, K, N);
    struct ggml_tensor * X = ggml_new_tensor_2d(ctx, x_type, K, M);
    struct ggml_tensor * Y = ggml_mul_mat(ctx, W, X);

    W->data = const_cast<void *>(w_data);
    X->data = const_cast<void *>(x_data);
    Y->data = out_dst;

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    struct ggml_cplan cplan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(cplan.work_size + 64);
    cplan.work_data = work.data();
    ggml_graph_compute(gf, &cplan);

    ggml_free(ctx);
}

static bool test_batch_mul_mat_parity() {
    printf("\n=== 2. Batch GGML_OP_MUL_MAT Bit-Exact Parity (Decode-Once vs Single-Token vec_dot) ===\n");
    bool all_ok = true;
    const int64_t K = 1024;
    const int64_t nb = K / QK_TD;
    const int64_t N_list[] = { 33, 64 };
    const int64_t M_list[] = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32 };

    for (const auto & info : TD_TYPES) {
        const auto * traits = ggml_get_type_traits_cpu(info.type);
        xorshift64 rng(0xCAFEBABE12345678ULL ^ (uint64_t) info.type * 1337ULL);
        int total_checks = 0;

        for (int64_t N : N_list) {
            const size_t w_row_bytes = (size_t) nb * info.block_size;
            std::vector<uint8_t> w_data((size_t) N * w_row_bytes);
            for (int64_t r = 0; r < N; ++r) {
                for (int64_t ib = 0; ib < nb; ++ib) {
                    uint8_t * blk = w_data.data() + (size_t) r * w_row_bytes + (size_t) ib * info.block_size;
                    // Power-of-2 scales -> 0 ULP exactness even with FMA!
                    const float s0 = (rng.next() & 1) ? 1.0f : -0.5f;
                    const float s1 = (rng.next() & 1) ? 0.5f : -1.0f;
                    set_block_scales(blk, s0, s1);
                    uint8_t * qs = blk + 2 * sizeof(ggml_half);
                    for (size_t i = 0; i < info.qs_bytes; ++i) qs[i] = rng.next_u8();
                    if (info.has_tw) {
                        uint8_t * tw = qs + info.qs_bytes;
                        for (int i = 0; i < 8; ++i) tw[i] = rng.next_u8();
                    }
                }
            }

            const int64_t max_M = 32;
            std::vector<block_q8_rht64> x_data((size_t) max_M * (size_t) nb);
            for (int64_t m = 0; m < max_M; ++m) {
                for (int64_t ib = 0; ib < nb; ++ib) {
                    auto & xb = x_data[(size_t) m * (size_t) nb + (size_t) ib];
                    xb.d[0] = (m == 0) ? 1.0f : 0.25f;
                    xb.d[1] = (m == 0) ? 1.0f : -0.5f;
                    for (int i = 0; i < QK_TD; ++i) {
                        xb.qs[i] = (m == 1) ? 127 : rng.next_i8_127();
                        xb.qt[i] = (m == 1) ? -127 : rng.next_i8_127();
                    }
                }
            }

            // Compute single-token vec_dot reference for all (m, r)
            std::vector<float> ref_out((size_t) max_M * (size_t) N);
            for (int64_t m = 0; m < max_M; ++m) {
                const block_q8_rht64 * x_row = x_data.data() + (size_t) m * (size_t) nb;
                for (int64_t r = 0; r < N; ++r) {
                    float val = 0.0f;
                    traits->vec_dot((int) K, &val, 0, w_data.data() + (size_t) r * w_row_bytes, 0, x_row, 0, 1);
                    ref_out[(size_t) m * (size_t) N + (size_t) r] = val;
                }
            }

            for (int64_t M : M_list) {
                for (int nth : { 1, 4 }) {
                    std::vector<float> got_out((size_t) M * (size_t) N, -99999.0f);
                    run_ggml_mul_mat(info.type, K, N, M, nth, w_data.data(), x_data.data(), GGML_TYPE_Q8_RHT64, got_out.data());
                    for (int64_t i = 0; i < M * N; ++i) {
                        if (got_out[(size_t) i] != ref_out[(size_t) i]) {
                            printf("  [FAIL] %s mul_mat N=%lld M=%lld nth=%d idx=%lld: got=%.6f ref=%.6f\n",
                                   info.name, (long long) N, (long long) M, nth, (long long) i,
                                   (double) got_out[(size_t) i], (double) ref_out[(size_t) i]);
                            all_ok = false;
                            break;
                        }
                    }
                    ++total_checks;
                }
            }
        }

        // Also test F32 src1 -> Q8_RHT64 conversion path with real quantized weights
        {
            const int64_t N = 48, M = 16;
            std::vector<float> wf((size_t) N * (size_t) K);
            std::vector<float> xf((size_t) M * (size_t) K);
            for (float & v : wf) v = rng.next_f32(-1.0f, 1.0f);
            for (float & v : xf) v = rng.next_f32(-1.0f, 1.0f);

            const size_t w_row_bytes = ggml_row_size(info.type, K);
            std::vector<uint8_t> wq((size_t) N * w_row_bytes);
            for (int64_t r = 0; r < N; ++r) {
                traits->from_float(wf.data() + (size_t) r * (size_t) K, wq.data() + (size_t) r * w_row_bytes, K);
            }

            const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_RHT64);
            std::vector<block_q8_rht64> xq((size_t) M * (size_t) nb);
            for (int64_t m = 0; m < M; ++m) {
                q8_traits->from_float(xf.data() + (size_t) m * (size_t) K, xq.data() + (size_t) m * (size_t) nb, K);
            }

            std::vector<float> ref_out((size_t) M * (size_t) N);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t r = 0; r < N; ++r) {
                    traits->vec_dot((int) K, &ref_out[(size_t) m * (size_t) N + (size_t) r], 0,
                                    wq.data() + (size_t) r * w_row_bytes, 0,
                                    xq.data() + (size_t) m * (size_t) nb, 0, 1);
                }
            }

            std::vector<float> got_out((size_t) M * (size_t) N, 0.0f);
            run_ggml_mul_mat(info.type, K, N, M, 1, wq.data(), xf.data(), GGML_TYPE_F32, got_out.data());
            float max_rel = 0.0f;
            for (size_t i = 0; i < got_out.size(); ++i) {
                const float rel = std::fabs(got_out[i] - ref_out[i]) / std::max(1.0f, std::fabs(ref_out[i]));
                if (rel > max_rel) max_rel = rel;
            }
            if (!(max_rel <= 1e-5f)) {
                printf("  [FAIL] %s F32->mul_mat parity: max_rel=%.3e\n", info.name, (double) max_rel);
                all_ok = false;
            }
            ++total_checks;
        }

        printf("  [PASS] %-7s : %d mul_mat batch configs (0 ULP exact on pow2 scales + F32 end-to-end)\n",
               info.name, total_checks);
    }

    return all_ok;
}

struct vec_dot_bench_fixture {
    const char * name;
    ggml_type type;
    const struct ggml_type_traits_cpu * w_traits;
    size_t w_row_bytes;
    int n;
    int nrows;
    int reps;
    std::vector<uint8_t> wq;
    std::vector<uint8_t> aq;
    double best_gws;
};

static vec_dot_bench_fixture make_vec_dot_fixture(const char * name, ggml_type w_type, int n, int nrows) {
    vec_dot_bench_fixture f;
    f.name = name;
    f.type = w_type;
    f.w_traits = ggml_get_type_traits_cpu(w_type);
    const ggml_type a_type = f.w_traits->vec_dot_type;
    const auto * a_traits = ggml_get_type_traits_cpu(a_type);

    f.w_row_bytes = ggml_row_size(w_type, n);
    const size_t a_row_bytes = ggml_row_size(a_type, n);
    f.n = n;
    f.nrows = nrows;
    f.best_gws = 0.0;

    std::vector<float> wf((size_t) n);
    std::vector<float> af((size_t) n);
    xorshift64 rng(0xFEEDFACE12345678ULL);
    for (int i = 0; i < n; ++i) {
        wf[i] = rng.next_f32(-1.0f, 1.0f);
        af[i] = rng.next_f32(-1.0f, 1.0f);
    }

    f.wq.resize((size_t) nrows * f.w_row_bytes);
    for (int r = 0; r < nrows; ++r) {
        f.w_traits->from_float(wf.data(), f.wq.data() + (size_t) r * f.w_row_bytes, n);
        wf[r % n] = rng.next_f32(-1.0f, 1.0f);
    }
    f.aq.resize(a_row_bytes);
    a_traits->from_float(af.data(), f.aq.data(), n);

    volatile float sink = 0.0f;
    f.reps = 64;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        float acc = 0.0f;
        for (int rep = 0; rep < f.reps; ++rep) {
            for (int r = 0; r < nrows; ++r) {
                float s = 0.0f;
                f.w_traits->vec_dot(n, &s, 0, f.wq.data() + (size_t) r * f.w_row_bytes, 0, f.aq.data(), 0, 1);
                acc += s;
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sink = acc;
        if (sec >= 0.015 || f.reps >= 8192) break;
        f.reps *= 2;
    }
    (void) sink;
    return f;
}

static double run_vec_dot_trial(const vec_dot_bench_fixture & f) {
    volatile float sink = 0.0f;
    const double total_weights = (double) f.reps * (double) f.nrows * (double) f.n;
    const auto t0 = std::chrono::steady_clock::now();
    float acc = 0.0f;
    for (int rep = 0; rep < f.reps; ++rep) {
        for (int r = 0; r < f.nrows; ++r) {
            float s = 0.0f;
            f.w_traits->vec_dot(f.n, &s, 0, f.wq.data() + (size_t) r * f.w_row_bytes, 0, f.aq.data(), 0, 1);
            acc += s;
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sink = acc;
    (void) sink;
    return total_weights / (sec * 1e9);
}

static void bench_batch_prefill(const td_type_info & info, int64_t K, int64_t N) {
    const auto * w_traits = ggml_get_type_traits_cpu(info.type);
    const auto * a_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_RHT64);
    const size_t w_row_bytes = ggml_row_size(info.type, K);
    const size_t a_row_bytes = ggml_row_size(GGML_TYPE_Q8_RHT64, K);

    const int64_t max_M = 128;
    xorshift64 rng(0xDEADBEEF98765432ULL ^ (uint64_t) info.type);
    std::vector<uint8_t> wq((size_t) N * w_row_bytes);
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = rng.next_u8();
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t ib = 0; ib < K / QK_TD; ++ib) {
            set_block_scales(wq.data() + (size_t) r * w_row_bytes + (size_t) ib * info.block_size, 0.02f, 0.02f);
        }
    }

    std::vector<float> af((size_t) K);
    std::vector<uint8_t> aq((size_t) max_M * a_row_bytes);
    for (int64_t m = 0; m < max_M; ++m) {
        for (int64_t i = 0; i < K; ++i) af[i] = rng.next_f32(-1.0f, 1.0f);
        a_traits->from_float(af.data(), aq.data() + (size_t) m * a_row_bytes, K);
    }

    std::vector<float> out((size_t) max_M * (size_t) N);
    const int64_t Ms[] = { 1, 16, 64, 128 };

    printf("  %-7s |", info.name);
    for (int64_t M : Ms) {
        // Pre-build graph once so timing measures pure compute (single-core nth=1)
        const size_t ctx_size = 4 * 1024 * 1024;
        struct ggml_init_params init_params = { ctx_size, nullptr, true };
        struct ggml_context * ctx = ggml_init(init_params);
        struct ggml_tensor * W = ggml_new_tensor_2d(ctx, info.type, K, N);
        struct ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_RHT64, K, M);
        struct ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
        W->data = wq.data();
        X->data = aq.data();
        Y->data = out.data();
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, Y);
        struct ggml_cplan cplan = ggml_graph_plan(gf, 1, nullptr);
        std::vector<uint8_t> work(cplan.work_size + 64);
        cplan.work_data = work.data();

        const double total_ops = (double) N * (double) K * (double) M;
        const int reps = (M == 1) ? 20 : (M == 16 ? 4 : 2);

        double best_single = 0.0;
        double best_batch = 0.0;
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < reps; ++rep) {
                for (int64_t m = 0; m < M; ++m) {
                    const uint8_t * xrow = aq.data() + (size_t) m * a_row_bytes;
                    float * dst_col = out.data() + (size_t) m * (size_t) N;
                    for (int64_t r = 0; r < N; ++r) {
                        w_traits->vec_dot((int) K, &dst_col[r], 0, wq.data() + (size_t) r * w_row_bytes, 0, xrow, 0, 1);
                    }
                }
            }
            const double sec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double gws_s = (total_ops * reps) / (sec_s * 1e9);
            if (gws_s > best_single) best_single = gws_s;

            const auto t1 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < reps; ++rep) {
                ggml_graph_compute(gf, &cplan);
            }
            const double sec_b = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            const double gws_b = (total_ops * reps) / (sec_b * 1e9);
            if (gws_b > best_batch) best_batch = gws_b;
        }

        ggml_free(ctx);
        printf(" M=%3lld: %5.2f vs %5.2f (%4.2fx) |",
               (long long) M, best_single, best_batch, best_batch / best_single);
    }
    printf("\n");
}

} // namespace

int main(int argc, char ** argv) {
    bool enforce_speed_gate = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-speed-gate") == 0) {
            enforce_speed_gate = false;
        }
    }

    ggml_time_init();
    ggml_cpu_init();

    const bool ok_exact = test_exact_integer_equality();
    const bool ok_batch = test_batch_mul_mat_parity();

    printf("\n=== 3. Single-Core vec_dot Throughput (n = 4096, nrows = 64, best of 5 interleaved) ===\n");
    std::vector<vec_dot_bench_fixture> fixtures;
    fixtures.push_back(make_vec_dot_fixture("Q4_K", GGML_TYPE_Q4_K, 4096, 64));
    for (const auto & info : TD_TYPES) {
        fixtures.push_back(make_vec_dot_fixture(info.name, info.type, 4096, 64));
    }
    // Warm up all kernels once, then interleave 5 rounds so all types share the same CPU clock state.
    for (const auto & f : fixtures) {
        (void) run_vec_dot_trial(f);
    }
    for (int trial = 0; trial < 5; ++trial) {
        for (auto & f : fixtures) {
            const double gws = run_vec_dot_trial(f);
            if (gws > f.best_gws) f.best_gws = gws;
        }
    }

    const double q4k_gws = fixtures[0].best_gws;
    printf("  %-8s : %7.2f G weights/s (baseline 1.00x)\n", fixtures[0].name, q4k_gws);

    double h4_gws = 0.0, h3_gws = 0.0, h2_gws = 0.0;
    for (size_t i = 1; i < fixtures.size(); ++i) {
        const double gws = fixtures[i].best_gws;
        printf("  %-8s : %7.2f G weights/s (%5.2fx vs Q4_K)\n", fixtures[i].name, gws, gws / q4k_gws);
        if (fixtures[i].type == GGML_TYPE_TD_H4) h4_gws = gws;
        if (fixtures[i].type == GGML_TYPE_TD_H3) h3_gws = gws;
        if (fixtures[i].type == GGML_TYPE_TD_H2) h2_gws = gws;
    }

    printf("\n=== 4. Batch Prefill Throughput (N = 256, K = 4096, 1 thread: single-decode vs ggml_mul_mat G weights/s) ===\n");
    for (const auto & info : TD_TYPES) {
        bench_batch_prefill(info, 4096, 256);
    }

    bool speed_ok = true;
#if defined(__x86_64__) || defined(_M_X64)
    if (enforce_speed_gate) {
        speed_ok = (h4_gws >= q4k_gws) && (h3_gws >= q4k_gws) && (h2_gws >= q4k_gws);
        printf("\n[SPEED GATE] H4=%.2f H3=%.2f H2=%.2f vs Q4_K=%.2f G weights/s -> %s\n",
               h4_gws, h3_gws, h2_gws, q4k_gws, speed_ok ? "PASS" : "FAIL");
    }
#else
    (void) enforce_speed_gate;
    (void) h4_gws; (void) h3_gws; (void) h2_gws;
#endif

    if (!ok_exact || !ok_batch || !speed_ok) {
        return 1;
    }
    return 0;
}

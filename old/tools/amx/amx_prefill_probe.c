/* AMX prefill probe — the gating measurement for the AMX kernel bet
 * (docs/decode-autotuning-direction.md, AMX section; Snug handoff
 * 4c89df8, picked up by the Ardent line).
 *
 * Question it answers: on a real SPR node, how much faster is exact
 * int8-limb GEMM on the AMX tile unit (tdpbssd/tdpbusd) than the best
 * AVX-512 vpmaddwd int16 path, at prefill shapes (M tokens x K cols x
 * N rows), including the 4x pass overhead the limb decomposition
 * costs? M=1 is included deliberately: it measures the GEMV
 * underutilization (a 16-row tile computing for one token).
 *
 * Datapath (proven in reference/v3/verify_int8_limb_gemm.py):
 *   x(int16) = xhi*2^8 + xlo   xlo unsigned u8, xhi signed s8
 *   w(|w|<=2^8) = w1*2^7 + w0  w0 in [-64,63], w1 in [-2,2], both s8
 *   y = P(xlo,w0) + P(xlo,w1)<<7 + P(xhi,w0)<<8 + P(xhi,w1)<<15
 * xlo passes use tdpbusd (unsigned A tile), xhi passes tdpbssd.
 * Every pass is exact in the int32 tile accumulators for K <= 2^17;
 * recombination is exact in int64. Bit-exactness is REQUIRED: both
 * candidate kernels must match the scalar int64 reference exactly or
 * the probe FAILs.
 *
 * Single-threaded on purpose: this compares the per-core multiply
 * datapath. Core scaling is the NUMA/pool thread, not this probe.
 *
 * Claim class of every number printed here: kernel-microbench,
 * synthetic operands in production ranges, NOT the model, NOT tok/s.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <immintrin.h>
#include <unistd.h>
#include <sys/syscall.h>

#define W_BOUND 160          /* codec value bound; cache gate is 2^8 */
#define TILE_M 16
#define TILE_N 16
#define TILE_K 64

/* ------------------------------------------------ feature detection */
static void cpuid7(uint32_t sub, uint32_t out[4]) {
    __asm__ volatile("cpuid"
                     : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                     : "a"(7), "c"(sub));
}
static int has_amx_int8(void) {
    uint32_t r[4];
    cpuid7(0, r);
    return !!(r[3] & (1u << 25)) && !!(r[3] & (1u << 24)); /* int8+tile */
}

#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
static int amx_request_permission(void) {
#ifdef __linux__
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
#else
    return 0; /* AMX tile-data permission is a Linux XSTATE mechanism */
#endif
}

/* ------------------------------------------------------- tile config */
typedef struct {
    uint8_t palette;
    uint8_t start_row;
    uint8_t rsvd[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) tilecfg;

/* Snug review finding (f67302f): release tile state after every AMX
 * section — a lingering tile config penalizes subsequent non-AMX code
 * and would inflate the vpmaddwd baseline timed after it. */
__attribute__((target("amx-tile")))
static void amx_release(void) { _tile_release(); }

__attribute__((target("amx-tile")))
static void amx_configure(void) {
    tilecfg c;
    memset(&c, 0, sizeof c);
    c.palette = 1;
    /* tmm0..3 = C accumulators (16x16 int32), tmm4 = A (16x64 bytes),
     * tmm5..6 = B w0/w1 planes (16x64 bytes, VNNI) */
    for (int t = 0; t < 7; t++) { c.rows[t] = 16; c.colsb[t] = 64; }
    _tile_loadconfig(&c);
}

/* ------------------------------------------------------------ timing */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* --------------------------------------------------- scalar reference */
static void gemm_ref(const int16_t *x, const int16_t *w, int64_t *y,
                     int M, int K, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t s = 0;
            const int16_t *xr = x + (size_t)m * K;
            const int16_t *wr = w + (size_t)n * K;
            for (int k = 0; k < K; k++) s += (int64_t)xr[k] * wr[k];
            y[(size_t)m * N + n] = s;
        }
}

/* ------------------------------------- AVX-512 vpmaddwd int16 baseline
 * Same inner structure as the engine's dq_wide16_avx512 (Snug's
 * kernel layer): 512-bit madd, int32 lanes widened to int64 every
 * 2048 elements (64 madds, pair-sum < 2^24, 64*2^24 < 2^31 safe for
 * |w|<=2^8). Blocked 4 tokens per weight-row sweep so prefill reuses
 * the streamed W row across tokens — the honest prefill shape of the
 * existing path, not a strawman GEMV loop. */
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void gemm_avx512(const int16_t *x, const int16_t *w, int64_t *y,
                        int M, int K, int N, int MB) {
    for (int m0 = 0; m0 < M; m0 += MB) {
        int mb = M - m0 < MB ? M - m0 : MB;
        for (int n = 0; n < N; n++) {
            const int16_t *wr = w + (size_t)n * K;
            int64_t s[MB];
            for (int i = 0; i < MB; i++) s[i] = 0;
            for (int k0 = 0; k0 < K; k0 += 2048) {
                int kend = K - k0 < 2048 ? K : k0 + 2048;
                __m512i a32[MB];
                for (int i = 0; i < mb; i++) a32[i] = _mm512_setzero_si512();
                for (int k = k0; k + 32 <= kend; k += 32) {
                    __m512i wv = _mm512_loadu_si512((const void *)(wr + k));
                    for (int i = 0; i < mb; i++) {
                        __m512i xv = _mm512_loadu_si512(
                            (const void *)(x + (size_t)(m0 + i) * K + k));
                        a32[i] = _mm512_add_epi32(a32[i],
                                                  _mm512_madd_epi16(wv, xv));
                    }
                }
                for (int i = 0; i < mb; i++)
                    s[i] += _mm512_reduce_add_epi64(_mm512_add_epi64(
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[i])),
                        _mm512_cvtepi32_epi64(
                            _mm512_extracti64x4_epi64(a32[i], 1))));
            }
            for (int i = 0; i < mb; i++)
                y[(size_t)(m0 + i) * N + n] = s[i];
        }
    }
}

/* ----------------------------------------------------- AMX limb GEMM */
/* Pack one weight limb plane (N x K int8, row-major per output row)
 * into VNNI B tiles: b[nblk][kblk] is a 16x64-byte tile whose row r,
 * byte 4*n+i holds w[n0+n][k0+4*r+i]. */
static void pack_b_vnni(const int8_t *wp, int8_t *packed, int K, int N) {
    int nblks = N / TILE_N, kblks = K / TILE_K;
    for (int nb = 0; nb < nblks; nb++)
        for (int kb = 0; kb < kblks; kb++) {
            int8_t *t = packed + ((size_t)nb * kblks + kb) * (16 * 64);
            for (int r = 0; r < 16; r++)
                for (int n = 0; n < 16; n++)
                    for (int i = 0; i < 4; i++)
                        t[r * 64 + n * 4 + i] =
                            wp[(size_t)(nb * TILE_N + n) * K
                               + kb * TILE_K + 4 * r + i];
        }
}

/* M padded to a multiple of 16 by the caller (zero rows). The M=1
 * decode shape thus pays the full 16-row tile — that underutilization
 * is part of what this probe measures. */
__attribute__((target("amx-tile,amx-int8")))
static void gemm_amx(const uint8_t *xlo, const int8_t *xhi,
                     const int8_t *b0, const int8_t *b1,
                     int64_t *y, int Mp, int K, int N,
                     int32_t *c00, int32_t *c01, int32_t *c10, int32_t *c11) {
    int kblks = K / TILE_K;
    for (int m0 = 0; m0 < Mp; m0 += TILE_M) {
        for (int nb = 0; nb < N / TILE_N; nb++) {
            _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
            const int8_t *bp0 = b0 + (size_t)nb * kblks * (16 * 64);
            const int8_t *bp1 = b1 + (size_t)nb * kblks * (16 * 64);
            for (int kb = 0; kb < kblks; kb++) {
                _tile_loadd(5, bp0 + (size_t)kb * (16 * 64), 64);
                _tile_loadd(6, bp1 + (size_t)kb * (16 * 64), 64);
                _tile_loadd(4, xlo + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbusd(0, 4, 5);
                _tile_dpbusd(1, 4, 6);
                _tile_loadd(4, xhi + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbssd(2, 4, 5);
                _tile_dpbssd(3, 4, 6);
            }
            _tile_stored(0, c00, 64);
            _tile_stored(1, c01, 64);
            _tile_stored(2, c10, 64);
            _tile_stored(3, c11, 64);
            for (int m = 0; m < TILE_M; m++)
                for (int n = 0; n < TILE_N; n++) {
                    int64_t v = (int64_t)c00[m * 16 + n]
                              + ((int64_t)c01[m * 16 + n] << 7)
                              + ((int64_t)c10[m * 16 + n] << 8)
                              + ((int64_t)c11[m * 16 + n] << 15);
                    y[(size_t)(m0 + m) * N + nb * TILE_N + n] = v;
                }
        }
    }
}

/* ------------------------------------------------------------- main */
static int64_t xrng = 0x5FC3A;
static int64_t rnd(void) { /* xorshift, deterministic */
    xrng ^= xrng << 13; xrng ^= xrng >> 7; xrng ^= xrng << 17;
    return xrng;
}

int main(int argc, char **argv) {
    int K = argc > 1 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : 4096;
    double target_s = argc > 3 ? atof(argv[3]) : 0.5;
    if (K % TILE_K || N % TILE_N) {
        puts("FAIL: K must be a multiple of 64 and N of 16");
        return 1;
    }
    /* 2..8 added for the decode-GEMM-via-limbs question (GEMV pivot,
     * David 2026-09-05): limb-planes-as-batch lands decode at M=np. */
    const int Ms[] = {1, 2, 4, 8, 16, 64, 256, 1024};
    const int nM = (int)(sizeof Ms / sizeof *Ms);
    int Mmax = Ms[nM - 1], Mpmax = (Mmax + 15) & ~15;

    printf("== amx_prefill_probe K=%d N=%d |w|<=%d x=int16 "
           "single-thread ==\n", K, N, W_BOUND);
    int amx_ok = has_amx_int8() && amx_request_permission();
    printf("amx-int8: %s\n", amx_ok ? "available+permitted" : "ABSENT");

    /* operands: weights |w|<=160 (codec bound), activations full int16 */
    int16_t *w16 = aligned_alloc(64, (size_t)N * K * 2);
    int16_t *x16 = aligned_alloc(64, (size_t)Mpmax * K * 2);
    int8_t *w0p = aligned_alloc(64, (size_t)N * K);
    int8_t *w1p = aligned_alloc(64, (size_t)N * K);
    uint8_t *xlo = aligned_alloc(64, (size_t)Mpmax * K);
    int8_t *xhi = aligned_alloc(64, (size_t)Mpmax * K);
    int8_t *b0 = aligned_alloc(64, (size_t)N * K);
    int8_t *b1 = aligned_alloc(64, (size_t)N * K);
    int64_t *yref = malloc((size_t)Mmax * N * 8);
    int64_t *ycand = malloc((size_t)Mpmax * N * 8);
    int32_t *ct = aligned_alloc(64, 4 * 16 * 16 * 4);
    if (!w16 || !x16 || !w0p || !w1p || !xlo || !xhi || !b0 || !b1
        || !yref || !ycand || !ct) { puts("FAIL alloc"); return 1; }

    for (size_t i = 0; i < (size_t)N * K; i++) {
        int16_t w = (int16_t)((uint64_t)rnd() % (2 * W_BOUND + 1)) - W_BOUND;
        w16[i] = w;
        int8_t lo = (int8_t)((((int)w + 64) & 127) - 64);
        w0p[i] = lo;
        w1p[i] = (int8_t)((w - lo) >> 7);
    }
    memset(x16, 0, (size_t)Mpmax * K * 2);   /* zero pad rows */
    for (size_t i = 0; i < (size_t)Mmax * K; i++)
        x16[i] = (int16_t)(rnd() & 0xFFFF);
    for (size_t i = 0; i < (size_t)Mpmax * K; i++) {
        xlo[i] = (uint8_t)(x16[i] & 0xFF);
        xhi[i] = (int8_t)((x16[i] - (x16[i] & 0xFF)) >> 8);
    }
    pack_b_vnni(w0p, b0, K, N);
    pack_b_vnni(w1p, b1, K, N);

    puts("M | kernel | verify | s/iter | GMAC/s | vs-avx512");
    double avx_rate[16] = {0};
    for (int mi = 0; mi < nM; mi++) {
        int M = Ms[mi], Mp = (M + 15) & ~15;
        double macs = (double)M * K * N;
        gemm_ref(x16, w16, yref, M, K, N);

        for (int kern = 0; kern < 2; kern++) {
            if (kern == 1 && !amx_ok) { printf("%4d | amx | SKIP (no amx)\n", M); continue; }
            /* verify once (baseline verified at every MB it will race) */
            const int MBs[] = {4, 8, 16};
            const int nMB = 3;
            if (kern == 1) amx_configure();
            for (int bi = 0; bi < (kern == 0 ? nMB : 1); bi++) {
                memset(ycand, 0, (size_t)Mpmax * N * 8);
                if (kern == 0) gemm_avx512(x16, w16, ycand, M, K, N, MBs[bi]);
                else gemm_amx(xlo, xhi, b0, b1, ycand, Mp, K, N,
                              ct, ct + 256, ct + 512, ct + 768);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++)
                        if (ycand[(size_t)m * N + n] != yref[(size_t)m * N + n]) {
                            printf("MISMATCH kern=%d m=%d n=%d cand=%lld "
                                   "ref=%lld\nFAIL bit-exact gate\n", kern, m,
                                   n, (long long)ycand[(size_t)m * N + n],
                                   (long long)yref[(size_t)m * N + n]);
                            return 1;
                        }
            }
            /* time: warm up, then calibrate rep count to ~target_s.
             * Baseline races MB in {4,8,16}, best rate wins (fairness:
             * never a block-size-limited comparator). AMX sections are
             * bracketed configure/release so no tile state leaks into
             * baseline timing (Snug review). */
            double best = 0, best_dt = 0;
            int best_mb = 0;
            for (int bi = 0; bi < (kern == 0 ? nMB : 1); bi++) {
                int mb = MBs[bi];
                if (kern == 0) gemm_avx512(x16, w16, ycand, M, K, N, mb);
                else gemm_amx(xlo, xhi, b0, b1, ycand, Mp, K, N,
                              ct, ct + 256, ct + 512, ct + 768);
                int reps = 1;
                double t0, dt;
                for (;;) {
                    t0 = now_s();
                    for (int r = 0; r < reps; r++) {
                        if (kern == 0)
                            gemm_avx512(x16, w16, ycand, M, K, N, mb);
                        else gemm_amx(xlo, xhi, b0, b1, ycand, Mp, K, N,
                                      ct, ct + 256, ct + 512, ct + 768);
                    }
                    dt = now_s() - t0;
                    if (dt >= target_s || reps > (1 << 24)) break;
                    reps = dt < 1e-3 ? reps * 32
                                     : (int)(reps * (target_s * 1.3 / dt)) + 1;
                }
                double rate = macs * reps / dt / 1e9;
                if (rate > best) { best = rate; best_dt = dt / reps; best_mb = mb; }
            }
            if (kern == 1) amx_release();
            if (kern == 0) {
                avx_rate[mi] = best;
                printf("%4d | avx512-w16(mb%d) | exact | %.4g | %8.2f | 1.00x\n",
                       M, best_mb, best_dt, best);
            } else {
                printf("%4d | amx-limb4 | exact | %.4g | %8.2f | %.2fx\n",
                       M, best_dt, best, best / avx_rate[mi]);
            }
            fflush(stdout);
        }
    }
    puts("probe done (claim class: kernel-microbench, synthetic "
         "operands in production ranges; not the model, not tok/s)");
    return 0;
}

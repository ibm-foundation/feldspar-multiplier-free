/* AMX span->ratio probe — AMX advantage as a function of operand
 * width, at attention shapes. (Ardent line; follows the 001/002
 * probes. Decision: at what aligned-operand span does AMX stop
 * winning? Converts Snug's glue span census into an immediate
 * verdict, and prices width-30/62 profiles and wide AV weights
 * without further runs.)
 *
 * Operands span 8*na / 8*nb bits (na,nb limbs at radix 2^8,
 * unsigned-low/signed-top — the shared aligned-operand convention).
 * Kernels, all bit-exact vs a scalar __int128 reference:
 *   amx      : na x nb tile passes (tdpbuud/usd/sud/ssd), merge <<8(i+j)
 *   avx r8   : na x nb vpmaddwd passes, limbs in int16 lanes
 *              (products <= 2^16 — no in-loop widening needed)
 *   avx r15  : pa x pb vpmaddwd passes on balanced 15-bit planes
 *              (products to 2^28 — widen every 2 madds)
 * Baseline = best of the two AVX schemes per cell (this also measures
 * Snug's radix-8-for-glue hypothesis from the vpmaddwd side).
 * Identity + bounds proven: reference/v3/verify_int8_limb_general.py.
 * Single-threaded. Claim class: kernel-microbench, synthetic
 * operands, attention-SHAPED GEMMs, not the model, not tok/s.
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

typedef __int128 i128;
#define TILE_M 16
#define TILE_N 16
#define TILE_K 64
#define MAXL 4

static void cpuid7(uint32_t sub, uint32_t out[4]) {
    __asm__ volatile("cpuid"
                     : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                     : "a"(7), "c"(sub));
}
static int has_amx_int8(void) {
    uint32_t r[4];
    cpuid7(0, r);
    return !!(r[3] & (1u << 25)) && !!(r[3] & (1u << 24));
}
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
static int amx_request_permission(void) {
#ifdef __linux__
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
#else
    return 0;
#endif
}
typedef struct {
    uint8_t palette, start_row, rsvd[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) tilecfg;
__attribute__((target("amx-tile")))
static void amx_configure(void) {
    tilecfg c;
    memset(&c, 0, sizeof c);
    c.palette = 1;
    for (int t = 0; t < 8; t++) { c.rows[t] = 16; c.colsb[t] = 64; }
    _tile_loadconfig(&c);
}
__attribute__((target("amx-tile")))
static void amx_release(void) { _tile_release(); }
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}
static int64_t xrng = 0x51A9;
static int64_t rnd(void) {
    xrng ^= xrng << 13; xrng ^= xrng >> 7; xrng ^= xrng << 17;
    return xrng;
}

/* -------- operand construction: limbs are the source of truth ----- */
/* planes8[l]: byte plane l (u8 for l<n-1, s8 top), each [rows][K].
 * val[]: reconstructed i128. planes15[p]: int16 balanced planes. */
static int build15(const i128 *val, int16_t **p15, size_t n, int nbits) {
    int p = (nbits + 13) / 15;      /* start guess; grow if top spills */
    for (;;) {
        int ok = 1;
        for (size_t i = 0; i < n && ok; i++) {
            i128 t = val[i];
            for (int q = 0; q < p - 1; q++) {
                int32_t l = (int32_t)(((t + (1 << 14)) & ((1 << 15) - 1))
                                      - (1 << 14));
                p15[q][i] = (int16_t)l;
                t = (t - l) >> 15;
            }
            if (t < -(1 << 14) || t >= (1 << 14)) ok = 0;
            else p15[p - 1][i] = (int16_t)t;
        }
        if (ok) return p;
        p++;
    }
}

/* -------- AVX baselines -------- */
/* radix-8: limbs in int16 lanes; products <= 65025, pair-sum < 2^17,
 * K<=2^13 madds safe in int32 — widen once per row. */
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void avx_pass_r8(const int16_t *a, const int16_t *b, int64_t *y,
                        int M, int K, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            const int16_t *ar = a + (size_t)m * K, *br = b + (size_t)n * K;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < K; k += 32)
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(
                    _mm512_loadu_si512((const void *)(ar + k)),
                    _mm512_loadu_si512((const void *)(br + k))));
            y[(size_t)m * N + n] = _mm512_reduce_add_epi64(_mm512_add_epi64(
                _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc)),
                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(acc, 1))));
        }
}
/* radix-15: balanced planes; widen every 2 madds (products to 2^28). */
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void avx_pass_r15(const int16_t *a, const int16_t *b, int64_t *y,
                         int M, int K, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            const int16_t *ar = a + (size_t)m * K, *br = b + (size_t)n * K;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < K; k += 64) {
                __m512i s32 = _mm512_add_epi32(
                    _mm512_madd_epi16(
                        _mm512_loadu_si512((const void *)(ar + k)),
                        _mm512_loadu_si512((const void *)(br + k))),
                    _mm512_madd_epi16(
                        _mm512_loadu_si512((const void *)(ar + k + 32)),
                        _mm512_loadu_si512((const void *)(br + k + 32))));
                acc = _mm512_add_epi64(acc, _mm512_add_epi64(
                    _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s32)),
                    _mm512_cvtepi32_epi64(
                        _mm512_extracti64x4_epi64(s32, 1))));
            }
            y[(size_t)m * N + n] = _mm512_reduce_add_epi64(acc);
        }
}

/* -------- AMX kernel: general na x nb -------- */
static void pack_vnni(const int8_t *p, int8_t *out, int K, int N) {
    int nblks = N / TILE_N, kblks = K / TILE_K;
    for (int nb = 0; nb < nblks; nb++)
        for (int kb = 0; kb < kblks; kb++) {
            int8_t *t = out + ((size_t)nb * kblks + kb) * (16 * 64);
            for (int r = 0; r < 16; r++)
                for (int n = 0; n < 16; n++)
                    for (int i = 0; i < 4; i++)
                        t[r * 64 + n * 4 + i] =
                            p[(size_t)(nb * TILE_N + n) * K
                              + kb * TILE_K + 4 * r + i];
        }
}
/* variant: 0=uu 1=us 2=su 3=ss; C tile = i (0..3); A in 6, B in 7.
 * NOTE: c must be a BARE literal token — gcc's _tile_dp* are
 * token-pasting macros and "(0)" lands verbatim in the asm register
 * name (job 1436700 build failure: "bad register name %tmm(0)"). */
#define DPV(v, c) do { \
    if ((v) == 0) _tile_dpbuud(c, 6, 7); \
    else if ((v) == 1) _tile_dpbusd(c, 6, 7); \
    else if ((v) == 2) _tile_dpbsud(c, 6, 7); \
    else _tile_dpbssd(c, 6, 7); } while (0)

__attribute__((target("amx-tile,amx-int8")))
static void amx_general(const int8_t *const *ap, const int8_t *const *bp,
                        i128 *y, int Mp, int K, int N, int na, int nb,
                        int32_t *ct) {
    int kblks = K / TILE_K;
    for (int m0 = 0; m0 < Mp; m0 += TILE_M)
        for (int nblk = 0; nblk < N / TILE_N; nblk++) {
            for (int j = 0; j < nb; j++) {
                switch (na) {   /* zero C tiles 0..na-1 */
                case 4: _tile_zero(3); /* fall through */
                case 3: _tile_zero(2); /* fall through */
                default: _tile_zero(1); _tile_zero(0);
                }
                const int8_t *bpl = bp[j]
                    + (size_t)nblk * kblks * (16 * 64);
                for (int kb = 0; kb < kblks; kb++) {
                    _tile_loadd(7, bpl + (size_t)kb * (16 * 64), 64);
                    for (int i = 0; i < na; i++) {
                        _tile_loadd(6, ap[i] + (size_t)m0 * K
                                       + kb * TILE_K, K);
                        int v = ((i == na - 1) ? 2 : 0)
                              | ((j == nb - 1) ? 1 : 0);
                        switch (i) {
                        case 0: DPV(v, 0); break;
                        case 1: DPV(v, 1); break;
                        case 2: DPV(v, 2); break;
                        default: DPV(v, 3); break;
                        }
                    }
                }
                for (int i = 0; i < na; i++) {
                    switch (i) {
                    case 0: _tile_stored(0, ct, 64); break;
                    case 1: _tile_stored(1, ct, 64); break;
                    case 2: _tile_stored(2, ct, 64); break;
                    default: _tile_stored(3, ct, 64); break;
                    }
                    int sh = 8 * (i + j);
                    for (int m = 0; m < TILE_M; m++)
                        for (int n = 0; n < TILE_N; n++)
                            y[(size_t)(m0 + m) * N + nblk * TILE_N + n]
                                += (i128)((int64_t)ct[m * 16 + n]) << sh;
                }
            }
        }
}

int main(int argc, char **argv) {
    double target_s = argc > 1 ? atof(argv[1]) : 0.4;
    int amx_ok = has_amx_int8() && amx_request_permission();
    printf("== amx_limbs_probe (span->ratio) single-thread; amx-int8: %s "
           "==\n", amx_ok ? "available+permitted" : "ABSENT");
    puts("shape MxKxN | na x nb (spans) | kernel(passes) | verify | GMAC/s "
         "| vs-best-avx");

    /* shapes: QK-like and AV-like at seq 1024 */
    const int SH[2][3] = {{1024, 128, 1024}, {1024, 1024, 128}};
    const int combos[][2] = {{2, 2}, {3, 2}, {3, 3}, {4, 3}, {4, 4}};
    const int ncombo = 5;

    size_t capA = (size_t)1024 * 1024, capY = (size_t)1024 * 1024;
    int8_t *A8[MAXL], *B8[MAXL], *PB[MAXL];
    int16_t *A16[MAXL], *B16[MAXL], *A15[MAXL], *B15[MAXL];
    for (int l = 0; l < MAXL; l++) {
        A8[l] = aligned_alloc(64, capA); B8[l] = aligned_alloc(64, capA);
        PB[l] = aligned_alloc(64, capA);
        A16[l] = aligned_alloc(64, capA * 2); B16[l] = aligned_alloc(64, capA * 2);
        A15[l] = aligned_alloc(64, capA * 2); B15[l] = aligned_alloc(64, capA * 2);
        if (!A8[l] || !B8[l] || !PB[l] || !A16[l] || !B16[l] || !A15[l]
            || !B15[l]) { puts("FAIL alloc"); return 1; }
    }
    i128 *VA = malloc(capA * 16), *VB = malloc(capA * 16);
    i128 *R = malloc(capY * 16), *Y = malloc(capY * 16);
    int64_t *Y64 = malloc(capY * 8);
    int32_t *CT = aligned_alloc(64, 256 * 4);
    if (!VA || !VB || !R || !Y || !Y64 || !CT) { puts("FAIL alloc"); return 1; }
    /* tile config is bracketed around the AMX section ONLY (the 001-r2
     * review finding: lingering tile state inflates non-AMX timings) */

    for (int si = 0; si < 2; si++) {
        int M = SH[si][0], K = SH[si][1], N = SH[si][2];
        int Mp = M;                       /* M=1024, already 16-aligned */
        for (int ci = 0; ci < ncombo; ci++) {
            int na = combos[ci][0], nb = combos[ci][1];
            /* build operands from limbs (source of truth) */
            for (size_t i = 0; i < (size_t)Mp * K; i++) {
                i128 v = 0;
                for (int l = 0; l < na; l++) {
                    int32_t limb = l == na - 1
                        ? (int32_t)((uint64_t)rnd() % 256) - 128
                        : (int32_t)((uint64_t)rnd() % 256);
                    A8[l][i] = (int8_t)limb;
                    A16[l][i] = (int16_t)limb;
                    v += (i128)limb << (8 * l);
                }
                VA[i] = v;
            }
            for (size_t i = 0; i < (size_t)N * K; i++) {
                i128 v = 0;
                for (int l = 0; l < nb; l++) {
                    int32_t limb = l == nb - 1
                        ? (int32_t)((uint64_t)rnd() % 256) - 128
                        : (int32_t)((uint64_t)rnd() % 256);
                    B8[l][i] = (int8_t)limb;
                    B16[l][i] = (int16_t)limb;
                    v += (i128)limb << (8 * l);
                }
                VB[i] = v;
            }
            int pa = build15(VA, A15, (size_t)Mp * K, 8 * na);
            int pb = build15(VB, B15, (size_t)N * K, 8 * nb);
            for (int l = 0; l < nb; l++) pack_vnni(B8[l], PB[l], K, N);

            /* scalar reference */
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++) {
                    i128 s = 0;
                    for (int k = 0; k < K; k++)
                        s += VA[(size_t)m * K + k] * VB[(size_t)n * K + k];
                    R[(size_t)m * N + n] = s;
                }

            double macs = (double)M * K * N;
            double best_avx = 0;
            const char *best_name = "";
            /* --- avx radix-8 composite --- */
            for (int rep = 0; rep < 2; rep++) { /* rep0 verify, rep1 time */
                double t0 = now_s();
                int reps = 0;
                do {
                    memset(Y, 0, (size_t)M * N * 16);
                    for (int i = 0; i < na; i++)
                        for (int j = 0; j < nb; j++) {
                            avx_pass_r8(A16[i], B16[j], Y64, M, K, N);
                            int sh = 8 * (i + j);
                            for (size_t q = 0; q < (size_t)M * N; q++)
                                Y[q] += (i128)Y64[q] << sh;
                        }
                    reps++;
                } while (rep && now_s() - t0 < target_s);
                if (!rep) {
                    for (size_t q = 0; q < (size_t)M * N; q++)
                        if (Y[q] != R[q]) { puts("MISMATCH avx-r8\nFAIL"); return 1; }
                } else {
                    double rate = macs * reps / (now_s() - t0) / 1e9;
                    if (rate > best_avx) { best_avx = rate; best_name = "r8"; }
                    printf("%dx%dx%d | %dx%d (%d/%d bit) | avx-r8(%d) | exact "
                           "| %8.2f |\n", M, K, N, na, nb, 8 * na, 8 * nb,
                           na * nb, rate);
                }
            }
            /* --- avx radix-15 composite --- */
            for (int rep = 0; rep < 2; rep++) {
                double t0 = now_s();
                int reps = 0;
                do {
                    memset(Y, 0, (size_t)M * N * 16);
                    for (int i = 0; i < pa; i++)
                        for (int j = 0; j < pb; j++) {
                            avx_pass_r15(A15[i], B15[j], Y64, M, K, N);
                            int sh = 15 * (i + j);
                            for (size_t q = 0; q < (size_t)M * N; q++)
                                Y[q] += (i128)Y64[q] << sh;
                        }
                    reps++;
                } while (rep && now_s() - t0 < target_s);
                if (!rep) {
                    for (size_t q = 0; q < (size_t)M * N; q++)
                        if (Y[q] != R[q]) { puts("MISMATCH avx-r15\nFAIL"); return 1; }
                } else {
                    double rate = macs * reps / (now_s() - t0) / 1e9;
                    if (rate > best_avx) { best_avx = rate; best_name = "r15"; }
                    printf("%dx%dx%d | %dx%d | avx-r15(%d) | exact | %8.2f "
                           "|\n", M, K, N, na, nb, pa * pb, rate);
                }
            }
            /* --- amx composite --- */
            if (amx_ok) {
                const int8_t *ap[MAXL], *bp[MAXL];
                for (int l = 0; l < na; l++) ap[l] = A8[l];
                for (int l = 0; l < nb; l++) bp[l] = PB[l];
                amx_configure();
                for (int rep = 0; rep < 2; rep++) {
                    double t0 = now_s();
                    int reps = 0;
                    do {
                        memset(Y, 0, (size_t)M * N * 16);
                        amx_general(ap, bp, Y, Mp, K, N, na, nb, CT);
                        reps++;
                    } while (rep && now_s() - t0 < target_s);
                    if (!rep) {
                        for (size_t q = 0; q < (size_t)M * N; q++)
                            if (Y[q] != R[q]) { puts("MISMATCH amx\nFAIL"); return 1; }
                    } else {
                        double rate = macs * reps / (now_s() - t0) / 1e9;
                        printf("%dx%dx%d | %dx%d | amx(%d) | exact | %8.2f "
                               "| %.2fx (best avx=%s)\n", M, K, N, na, nb,
                               na * nb, rate, rate / best_avx, best_name);
                    }
                }
                amx_release();
            }
            fflush(stdout);
        }
    }
    puts("probe done (claim class: kernel-microbench, synthetic operands, "
         "span sweep at attention shapes; not the model, not tok/s)");
    return 0;
}

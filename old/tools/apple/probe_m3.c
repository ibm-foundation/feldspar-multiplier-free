/* probe_m3.c — Apple-silicon kernel primitive probes (Hearty line, 2026-09-05)
 *
 * Decision-facing microbenches (ledger D-hearty-1: laptop microbenching
 * granted; exact-fp granted IF VERIFIED). Synthetic data only — no model
 * workload. Every GEMM arm is VERIFY-BEFORE-TIME: bit-exact equality
 * against a scalar int64 reference is checked first, and a mismatch
 * aborts the arm before any rate is printed.
 *
 * Arms (K = N = 2048, M swept):
 *   smmla  — int8-limb GEMM via FEAT_I8MM vmmlaq_s32 (32 MACs/insn).
 *            The Apple analog of the SPR dq-amx int8-limb pattern.
 *   sdot   — int8 GEMM via vdotq_s32 (16 MACs/insn) baseline.
 *   mac16  — int16 widening-MAC GEMM (vmlal_s16, 4 MACs/insn): the
 *            dq-neon-family MAC discipline as a GEMM-shaped baseline.
 *   sgemm  — Accelerate cblas_sgemm on limb-valued fp32 operands
 *            (|a|<=64 7-bit x |b|<=32 6-bit, K=2048 → |sum| <= 2^22
 *            < 2^24, so every fp32 op is exact / rounding-free).
 *            Reaches the AMX coprocessor through the supported API.
 *            Verification: exact equality with the int64 reference,
 *            plus the magnitude bound asserted per cell.
 *   lut    — scalar u16-index → i16 table-load throughput (NEON has no
 *            gather; this is the gather replacement for coded-direct
 *            decode).
 *   tbl    — vqtbl4q_u8 64-byte-register permute throughput (the
 *            field-factored decode primitive; vpermw analog).
 *
 * Rates are GMAC/s (or Gop/s for lut/tbl) counting REAL work only
 * (M*N*K), so padding waste at small M is charged honestly.
 *
 * Build: make (clang -O3 -march=armv8.6-a+i8mm, -framework Accelerate)
 * Run:   ./probe_m3            (all arms)
 *        VECLIB_MAXIMUM_THREADS=1 ./probe_m3 sgemm   (single-thread BLAS)
 */

#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <Accelerate/Accelerate.h>

#define K 2048
#define N 2048
static const int M_LIST[] = {1, 4, 8, 16, 64, 128, 512};
#define N_M (int)(sizeof(M_LIST) / sizeof(M_LIST[0]))
#define M_MAX 512
#define MPAD_MAX (M_MAX + 4)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint32_t rng_state = 0x1234abcd;
static uint32_t xr(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

/* ---- data ------------------------------------------------------------ */
/* A: Mpad x K int8 in [-64,63] (7-bit limb); Bt: N x K int8 in [-32,31]
 * (6-bit limb). All GEMM arms compute C[m][n] = sum_k A[m][k]*Bt[n][k]. */
static int8_t  A8[MPAD_MAX * K];
static int8_t  Bt8[N * K];
static int16_t A16[MPAD_MAX * K];
static int16_t Bt16[N * K];
static int8_t  Apack[MPAD_MAX * K];   /* smmla row-pair packing  */
static int8_t  Bpack[N * K];          /* smmla col-pair packing  */
static float   Af[M_MAX * K];
static float   Bf[K * N];             /* K x N, row-major        */
static int64_t Cref[MPAD_MAX * N];
static int32_t C32[MPAD_MAX * N];
static float   Cf[M_MAX * N];
static volatile int64_t sink;

static void fill_data(void) {
    for (long i = 0; i < (long)M_MAX * K; i++)
        A8[i] = (int8_t)((int)(xr() % 128) - 64);        /* [-64,63] */
    for (long i = (long)M_MAX * K; i < (long)MPAD_MAX * K; i++) A8[i] = 0;
    for (long i = 0; i < (long)N * K; i++)
        Bt8[i] = (int8_t)((int)(xr() % 64) - 32);        /* [-32,31] */
    for (long i = 0; i < (long)MPAD_MAX * K; i++) A16[i] = A8[i];
    for (long i = 0; i < (long)N * K; i++) Bt16[i] = Bt8[i];
    for (long i = 0; i < (long)M_MAX * K; i++) Af[i] = (float)A8[i];
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) Bf[(long)k * N + n] = (float)Bt8[(long)n * K + k];
}

static void ref_gemm(int M) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t s = 0;
            const int8_t *a = A8 + (long)m * K, *b = Bt8 + (long)n * K;
            for (int k = 0; k < K; k++) s += (int64_t)a[k] * b[k];
            Cref[(long)m * N + n] = s;
        }
}

/* ---- smmla ----------------------------------------------------------- */
static void pack_smmla(int Mpad) {
    for (int rp = 0; rp < Mpad / 2; rp++)
        for (int kk = 0; kk < K / 8; kk++) {
            memcpy(Apack + ((long)rp * K + (long)kk * 8) * 2,     A8 + ((long)(2 * rp) * K + kk * 8),     8);
            memcpy(Apack + ((long)rp * K + (long)kk * 8) * 2 + 8, A8 + ((long)(2 * rp + 1) * K + kk * 8), 8);
        }
}
static void pack_smmla_b(void) {
    for (int cp = 0; cp < N / 2; cp++)
        for (int kk = 0; kk < K / 8; kk++) {
            memcpy(Bpack + ((long)cp * K + (long)kk * 8) * 2,     Bt8 + ((long)(2 * cp) * K + kk * 8),     8);
            memcpy(Bpack + ((long)cp * K + (long)kk * 8) * 2 + 8, Bt8 + ((long)(2 * cp + 1) * K + kk * 8), 8);
        }
}

static void smmla_gemm(int Mpad) {
    for (int mt = 0; mt < Mpad; mt += 4) {
        const int8_t *pa0 = Apack + (long)(mt / 2) * K * 2;
        const int8_t *pa1 = pa0 + (long)K * 2;
        for (int nt = 0; nt < N; nt += 8) {
            const int8_t *pb0 = Bpack + (long)(nt / 2) * K * 2;
            const int8_t *pb1 = pb0 + (long)K * 2;
            const int8_t *pb2 = pb1 + (long)K * 2;
            const int8_t *pb3 = pb2 + (long)K * 2;
            int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a02 = a00, a03 = a00;
            int32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            for (int kk = 0; kk < K / 8; kk++) {
                int8x16_t va0 = vld1q_s8(pa0 + kk * 16);
                int8x16_t va1 = vld1q_s8(pa1 + kk * 16);
                int8x16_t b0 = vld1q_s8(pb0 + kk * 16);
                int8x16_t b1 = vld1q_s8(pb1 + kk * 16);
                int8x16_t b2 = vld1q_s8(pb2 + kk * 16);
                int8x16_t b3 = vld1q_s8(pb3 + kk * 16);
                a00 = vmmlaq_s32(a00, va0, b0); a01 = vmmlaq_s32(a01, va0, b1);
                a02 = vmmlaq_s32(a02, va0, b2); a03 = vmmlaq_s32(a03, va0, b3);
                a10 = vmmlaq_s32(a10, va1, b0); a11 = vmmlaq_s32(a11, va1, b1);
                a12 = vmmlaq_s32(a12, va1, b2); a13 = vmmlaq_s32(a13, va1, b3);
            }
            int32x4_t accs[8] = {a00, a01, a02, a03, a10, a11, a12, a13};
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) {
                    int32x4_t acc = accs[i * 4 + j];
                    int r = mt + 2 * i, c = nt + 2 * j;
                    C32[(long)r * N + c]           = vgetq_lane_s32(acc, 0);
                    C32[(long)r * N + c + 1]       = vgetq_lane_s32(acc, 1);
                    C32[(long)(r + 1) * N + c]     = vgetq_lane_s32(acc, 2);
                    C32[(long)(r + 1) * N + c + 1] = vgetq_lane_s32(acc, 3);
                }
        }
    }
}

/* ---- sdot ------------------------------------------------------------ */
static void sdot_gemm(int Mpad) {
    for (int mt = 0; mt < Mpad; mt += 4)
        for (int nt = 0; nt < N; nt += 4) {
            int32x4_t acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = vdupq_n_s32(0);
            for (int kk = 0; kk < K; kk += 16) {
                int8x16_t a0 = vld1q_s8(A8 + (long)(mt + 0) * K + kk);
                int8x16_t a1 = vld1q_s8(A8 + (long)(mt + 1) * K + kk);
                int8x16_t a2 = vld1q_s8(A8 + (long)(mt + 2) * K + kk);
                int8x16_t a3 = vld1q_s8(A8 + (long)(mt + 3) * K + kk);
                int8x16_t b0 = vld1q_s8(Bt8 + (long)(nt + 0) * K + kk);
                int8x16_t b1 = vld1q_s8(Bt8 + (long)(nt + 1) * K + kk);
                int8x16_t b2 = vld1q_s8(Bt8 + (long)(nt + 2) * K + kk);
                int8x16_t b3 = vld1q_s8(Bt8 + (long)(nt + 3) * K + kk);
                acc[0][0] = vdotq_s32(acc[0][0], a0, b0); acc[0][1] = vdotq_s32(acc[0][1], a0, b1);
                acc[0][2] = vdotq_s32(acc[0][2], a0, b2); acc[0][3] = vdotq_s32(acc[0][3], a0, b3);
                acc[1][0] = vdotq_s32(acc[1][0], a1, b0); acc[1][1] = vdotq_s32(acc[1][1], a1, b1);
                acc[1][2] = vdotq_s32(acc[1][2], a1, b2); acc[1][3] = vdotq_s32(acc[1][3], a1, b3);
                acc[2][0] = vdotq_s32(acc[2][0], a2, b0); acc[2][1] = vdotq_s32(acc[2][1], a2, b1);
                acc[2][2] = vdotq_s32(acc[2][2], a2, b2); acc[2][3] = vdotq_s32(acc[2][3], a2, b3);
                acc[3][0] = vdotq_s32(acc[3][0], a3, b0); acc[3][1] = vdotq_s32(acc[3][1], a3, b1);
                acc[3][2] = vdotq_s32(acc[3][2], a3, b2); acc[3][3] = vdotq_s32(acc[3][3], a3, b3);
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    C32[(long)(mt + i) * N + nt + j] = vaddvq_s32(acc[i][j]);
        }
}

/* ---- mac16 ----------------------------------------------------------- */
static void mac16_gemm(int Mpad) {
    for (int mt = 0; mt < Mpad; mt += 2)
        for (int nt = 0; nt < N; nt += 4) {
            int32x4_t acc[2][4];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = vdupq_n_s32(0);
            for (int kk = 0; kk < K; kk += 8) {
                int16x8_t a0 = vld1q_s16(A16 + (long)(mt + 0) * K + kk);
                int16x8_t a1 = vld1q_s16(A16 + (long)(mt + 1) * K + kk);
                int16x8_t b[4];
                for (int j = 0; j < 4; j++) b[j] = vld1q_s16(Bt16 + (long)(nt + j) * K + kk);
                for (int j = 0; j < 4; j++) {
                    acc[0][j] = vmlal_s16(acc[0][j], vget_low_s16(a0), vget_low_s16(b[j]));
                    acc[0][j] = vmlal_high_s16(acc[0][j], a0, b[j]);
                    acc[1][j] = vmlal_s16(acc[1][j], vget_low_s16(a1), vget_low_s16(b[j]));
                    acc[1][j] = vmlal_high_s16(acc[1][j], a1, b[j]);
                }
            }
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++)
                    C32[(long)(mt + i) * N + nt + j] = vaddvq_s32(acc[i][j]);
        }
}

/* ---- verify + time --------------------------------------------------- */
static int verify_i32(int M) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            if ((int64_t)C32[(long)m * N + n] != Cref[(long)m * N + n]) {
                fprintf(stderr, "MISMATCH i32 at (%d,%d): %d vs %lld\n",
                        m, n, C32[(long)m * N + n], (long long)Cref[(long)m * N + n]);
                return 0;
            }
    return 1;
}
static int verify_f32(int M) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t r = Cref[(long)m * N + n];
            if (r >= (1LL << 24) || r <= -(1LL << 24)) {
                fprintf(stderr, "BOUND FAIL at (%d,%d): %lld\n", m, n, (long long)r);
                return 0;
            }
            if (Cf[(long)m * N + n] != (float)r) {
                fprintf(stderr, "MISMATCH f32 at (%d,%d): %.1f vs %lld\n",
                        m, n, (double)Cf[(long)m * N + n], (long long)r);
                return 0;
            }
        }
    return 1;
}

typedef void (*gemm_fn)(int);
static double bench(gemm_fn fn, int arg, double work) {
    double best = 0;
    for (int trial = 0; trial < 3; trial++) {
        fn(arg);                                   /* warm */
        int iters = 0; double t0 = now_s(), t1;
        do { fn(arg); sink += C32[0] + (int64_t)Cf[0]; iters++; t1 = now_s(); }
        while (t1 - t0 < 0.25);
        double rate = work * iters / (t1 - t0);
        if (rate > best) best = rate;
    }
    return best;
}

static void sgemm_run(int M) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                1.0f, Af, K, Bf, N, 0.0f, Cf, N);
}

/* ---- lut / tbl primitives -------------------------------------------- */
#define TABN 10240              /* the live-alphabet scale: ~10k symbols */
#define NIDX (1 << 22)
static int16_t lut_table[TABN];
static uint16_t lut_idx[NIDX];

static void lut_arm(void) {
    for (int i = 0; i < TABN; i++) lut_table[i] = (int16_t)(xr() & 0xffff);
    for (int i = 0; i < NIDX; i++) lut_idx[i] = (uint16_t)(xr() % TABN);
    double best = 0;
    for (int trial = 0; trial < 3; trial++) {
        int64_t acc[8] = {0};
        double t0 = now_s(); int reps = 0; double t1;
        do {
            for (long i = 0; i < NIDX; i += 8)
                for (int u = 0; u < 8; u++) acc[u] += lut_table[lut_idx[i + u]];
            reps++; t1 = now_s();
        } while (t1 - t0 < 0.25);
        for (int u = 0; u < 8; u++) sink += acc[u];
        double rate = (double)NIDX * reps / (t1 - t0);
        if (rate > best) best = rate;
    }
    printf("lut     scalar u16->i16 table load (%d-entry): %7.3f Glookup/s\n", TABN, best / 1e9);
}

static void tbl_arm(void) {
    uint8x16x4_t tab;
    uint8_t tb[64];
    for (int i = 0; i < 64; i++) tb[i] = (uint8_t)xr();
    tab = vld1q_u8_x4(tb);
    uint8x16_t v[8];
    for (int u = 0; u < 8; u++) {
        uint8_t seed[16];
        for (int i = 0; i < 16; i++) seed[i] = (uint8_t)(xr() & 63);
        v[u] = vld1q_u8(seed);
    }
    double best = 0;
    const long T = 1 << 22;
    for (int trial = 0; trial < 3; trial++) {
        double t0 = now_s(); int reps = 0; double t1;
        do {
            for (long i = 0; i < T; i++)
                for (int u = 0; u < 8; u++) v[u] = vqtbl4q_u8(tab, vandq_u8(v[u], vdupq_n_u8(63)));
            reps++; t1 = now_s();
        } while (t1 - t0 < 0.25);
        for (int u = 0; u < 8; u++) sink += vgetq_lane_u8(v[u], 0);
        double rate = (double)T * 8 * 16 * reps / (t1 - t0);   /* byte lookups */
        if (rate > best) best = rate;
    }
    printf("tbl     vqtbl4q 64B-register permute:          %7.3f Glookup/s (byte lookups)\n", best / 1e9);
}

/* ---------------------------------------------------------------------- */
static int want(const char *arm, int argc, char **argv) {
    if (argc < 2) return 1;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], arm)) return 1;
    return 0;
}

int main(int argc, char **argv) {
    double la[3];
    getloadavg(la, 3);
    printf("# probe_m3  K=N=%d  loadavg %.2f %.2f %.2f  (single thread except sgemm)\n",
           K, la[0], la[1], la[2]);
    fill_data();
    pack_smmla_b();

    int do_smmla = want("smmla", argc, argv), do_sdot = want("sdot", argc, argv);
    int do_mac16 = want("mac16", argc, argv), do_sgemm = want("sgemm", argc, argv);

    if (do_smmla || do_sdot || do_mac16 || do_sgemm) {
        printf("# GEMM arms: GMAC/s counting real work M*N*K (padding waste charged)\n");
        printf("%-7s %5s %10s %8s\n", "arm", "M", "GMAC/s", "verify");
        for (int mi = 0; mi < N_M; mi++) {
            int M = M_LIST[mi];
            double work = (double)M * N * K;
            ref_gemm(M);
            if (do_smmla) {
                int Mpad = (M + 3) & ~3;
                pack_smmla(Mpad);
                memset(C32, 0, sizeof(C32));
                smmla_gemm(Mpad);
                if (!verify_i32(M)) { printf("smmla   %5d  VERIFY FAIL — not timed\n", M); }
                else printf("%-7s %5d %10.2f %8s\n", "smmla", M, bench(smmla_gemm, Mpad, work) / 1e9, "PASS");
            }
            if (do_sdot) {
                int Mpad = (M + 3) & ~3;
                memset(C32, 0, sizeof(C32));
                sdot_gemm(Mpad);
                if (!verify_i32(M)) { printf("sdot    %5d  VERIFY FAIL — not timed\n", M); }
                else printf("%-7s %5d %10.2f %8s\n", "sdot", M, bench(sdot_gemm, Mpad, work) / 1e9, "PASS");
            }
            if (do_mac16) {
                int Mpad = (M + 1) & ~1;
                memset(C32, 0, sizeof(C32));
                mac16_gemm(Mpad);
                if (!verify_i32(M)) { printf("mac16   %5d  VERIFY FAIL — not timed\n", M); }
                else printf("%-7s %5d %10.2f %8s\n", "mac16", M, bench(mac16_gemm, Mpad, work) / 1e9, "PASS");
            }
            if (do_sgemm) {
                memset(Cf, 0, sizeof(Cf));
                sgemm_run(M);
                if (!verify_f32(M)) { printf("sgemm   %5d  VERIFY FAIL — not timed\n", M); }
                else printf("%-7s %5d %10.2f %8s\n", "sgemm", M, bench(sgemm_run, M, work) / 1e9, "PASS(exact)");
            }
            fflush(stdout);
        }
    }
    if (want("lut", argc, argv)) lut_arm();
    if (want("tbl", argc, argv)) tbl_arm();
    getloadavg(la, 3);
    printf("# end loadavg %.2f %.2f %.2f  sink=%lld\n", la[0], la[1], la[2], (long long)sink);
    return 0;
}

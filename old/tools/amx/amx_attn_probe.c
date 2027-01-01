/* AMX attention-GEMM probe — can AMX attack the attention glue?
 * (David, 2026-09-05: "if you can attack attention glue with AMX, do
 * so". Lane split with Snug: this is the AMX-tile side only.)
 *
 * Prefill attention per head is two GEMMs over RUNTIME data (no
 * prepare-time weight packing):
 *   QK: S[seq][seq] = Q[seq][dh] . K^T      contraction dh (64/128)
 *   AV: O[seq][dh]  = P[seq][seq] . V       contraction seq
 * Both operands decompose into int8 limbs two-sidedly because AMX has
 * ALL FOUR signedness variants (tdpbuud/usd/sud/ssd): unsigned low
 * byte + signed high part per side. int16 x int16 -> 4 passes, shifts
 * 0/8/8/16; int24 x int16 (wide aligned softmax weights) -> 6 passes,
 * 0/8/8/16/16/24. Proven: reference/v3/verify_int8_limb_qkav.py.
 *
 * What this probe decides: whether the SHORT CONTRACTION of QK (dh,
 * not 4096) and the pass overhead still beat the vpmaddwd int16
 * baseline at prefill shapes. B-side VNNI pack time is reported
 * separately (amortized over the GEMM in serving: K/V packed once per
 * layer, reused across all score rows).
 *
 * Bit-exactness REQUIRED: every kernel vs scalar int64 reference.
 * Single-threaded (per-core datapath). Claim class: kernel-microbench,
 * synthetic operands in production-shaped ranges, NOT the model.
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

#define TILE_M 16
#define TILE_N 16
#define TILE_K 64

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
    uint8_t palette;
    uint8_t start_row;
    uint8_t rsvd[14];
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
static int64_t xrng = 0xA77E17;
static int64_t rnd(void) {
    xrng ^= xrng << 13; xrng ^= xrng >> 7; xrng ^= xrng << 17;
    return xrng;
}

/* ---------------- scalar references ---------------- */
static void ref_i16(const int16_t *a, const int16_t *b, int64_t *y,
                    int M, int K, int N) { /* y = a[MxK] . b[NxK]^T */
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t s = 0;
            for (int k = 0; k < K; k++)
                s += (int64_t)a[(size_t)m * K + k] * b[(size_t)n * K + k];
            y[(size_t)m * N + n] = s;
        }
}
static void ref_i24(const int32_t *a, const int16_t *b, int64_t *y,
                    int M, int K, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t s = 0;
            for (int k = 0; k < K; k++)
                s += (int64_t)a[(size_t)m * K + k] * b[(size_t)n * K + k];
            y[(size_t)m * N + n] = s;
        }
}

/* ---------------- vpmaddwd baselines ----------------
 * a-blocked like the prefill weight probe (best-of MB race there was
 * mb4/mb8; attention contractions are short (QK) or the operand is
 * 2-plane (AV24), so we race mb {4,8} here too and report best). */
/* Operand model: 15-bit balanced activations (|v| < 2^14, the
 * width-15 aligned-operand case). Unlike the weight GEMM (|w| <= 2^8
 * bounds products at 2^23), activation x activation products reach
 * 2^28: a vpmaddwd pair-sum is 2^29, so int32 lanes hold only TWO
 * madds before widening. That per-2-madd widening is the structural
 * price vpmaddwd pays on attention dots — part of what this probe
 * measures. K must be a multiple of 64. */
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void base_i16(const int16_t *a, const int16_t *b, int64_t *y,
                     int M, int K, int N, int MB) {
    for (int m0 = 0; m0 < M; m0 += MB) {
        int mb = M - m0 < MB ? M - m0 : MB;
        for (int n = 0; n < N; n++) {
            const int16_t *br = b + (size_t)n * K;
            __m512i acc[16];
            for (int i = 0; i < mb; i++) acc[i] = _mm512_setzero_si512();
            for (int k = 0; k < K; k += 64) {
                __m512i b1 = _mm512_loadu_si512((const void *)(br + k));
                __m512i b2 = _mm512_loadu_si512((const void *)(br + k + 32));
                for (int i = 0; i < mb; i++) {
                    const int16_t *ar = a + (size_t)(m0 + i) * K + k;
                    __m512i s32 = _mm512_add_epi32(
                        _mm512_madd_epi16(
                            _mm512_loadu_si512((const void *)ar), b1),
                        _mm512_madd_epi16(
                            _mm512_loadu_si512((const void *)(ar + 32)), b2));
                    acc[i] = _mm512_add_epi64(acc[i], _mm512_add_epi64(
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s32)),
                        _mm512_cvtepi32_epi64(
                            _mm512_extracti64x4_epi64(s32, 1))));
                }
            }
            for (int i = 0; i < mb; i++)
                y[(size_t)(m0 + i) * N + n] =
                    _mm512_reduce_add_epi64(acc[i]);
        }
    }
}
/* int24 A as two balanced 15-bit int16 planes (the wide16 scheme):
 * a = pl + ph<<15. Two base_i16 passes + shift recombine. */
static void base_i24(const int16_t *apl, const int16_t *aph,
                     const int16_t *b, int64_t *y, int64_t *tmp,
                     int M, int K, int N, int MB) {
    base_i16(apl, b, y, M, K, N, MB);
    base_i16(aph, b, tmp, M, K, N, MB);
    for (size_t i = 0; i < (size_t)M * N; i++) y[i] += tmp[i] << 15;
}

/* ---------------- AMX kernels ---------------- */
/* VNNI-pack an int8 plane of the B operand (N rows x K cols). */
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

/* 4-pass int16 x int16: A limbs al(u8)/ah(s8), B planes bl(u8)/bh(s8)
 * VNNI-packed. y = uu + (us + su)<<8 + ss<<16. M padded to 16. */
__attribute__((target("amx-tile,amx-int8")))
static void amx_i16(const uint8_t *al, const int8_t *ah,
                    const int8_t *pbl, const int8_t *pbh,
                    int64_t *y, int Mp, int K, int N, int32_t *ct) {
    int kblks = K / TILE_K;
    for (int m0 = 0; m0 < Mp; m0 += TILE_M) {
        for (int nb = 0; nb < N / TILE_N; nb++) {
            _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
            const int8_t *tl = pbl + (size_t)nb * kblks * (16 * 64);
            const int8_t *th = pbh + (size_t)nb * kblks * (16 * 64);
            for (int kb = 0; kb < kblks; kb++) {
                _tile_loadd(5, tl + (size_t)kb * (16 * 64), 64);
                _tile_loadd(6, th + (size_t)kb * (16 * 64), 64);
                _tile_loadd(4, al + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbuud(0, 4, 5);
                _tile_dpbusd(1, 4, 6);
                _tile_loadd(4, ah + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbsud(2, 4, 5);
                _tile_dpbssd(3, 4, 6);
            }
            _tile_stored(0, ct, 64);
            _tile_stored(1, ct + 256, 64);
            _tile_stored(2, ct + 512, 64);
            _tile_stored(3, ct + 768, 64);
            for (int m = 0; m < TILE_M; m++)
                for (int n = 0; n < TILE_N; n++)
                    y[(size_t)(m0 + m) * N + nb * TILE_N + n] =
                        (int64_t)ct[m * 16 + n]
                        + (((int64_t)ct[256 + m * 16 + n]
                            + ct[512 + m * 16 + n]) << 8)
                        + ((int64_t)ct[768 + m * 16 + n] << 16);
        }
    }
}

/* 6-pass int24 x int16: A limbs p0(u8)/p1(u8)/p2(s8), B planes bl/bh.
 * y = p0bl + (p0bh+p1bl)<<8 + (p1bh+p2bl)<<16 + p2bh<<24. */
__attribute__((target("amx-tile,amx-int8")))
static void amx_i24(const uint8_t *p0, const uint8_t *p1, const int8_t *p2,
                    const int8_t *pbl, const int8_t *pbh,
                    int64_t *y, int Mp, int K, int N, int32_t *ct) {
    int kblks = K / TILE_K;
    for (int m0 = 0; m0 < Mp; m0 += TILE_M) {
        for (int nb = 0; nb < N / TILE_N; nb++) {
            _tile_zero(0); _tile_zero(1); _tile_zero(2);
            _tile_zero(3); _tile_zero(4); _tile_zero(5);
            const int8_t *tl = pbl + (size_t)nb * kblks * (16 * 64);
            const int8_t *th = pbh + (size_t)nb * kblks * (16 * 64);
            for (int kb = 0; kb < kblks; kb++) {
                _tile_loadd(7, tl + (size_t)kb * (16 * 64), 64);
                _tile_loadd(6, p0 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbuud(0, 6, 7);
                _tile_loadd(6, p1 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbuud(1, 6, 7);
                _tile_loadd(6, p2 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbsud(2, 6, 7);
                _tile_loadd(7, th + (size_t)kb * (16 * 64), 64);
                _tile_loadd(6, p0 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbusd(3, 6, 7);
                _tile_loadd(6, p1 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbusd(4, 6, 7);
                _tile_loadd(6, p2 + (size_t)m0 * K + kb * TILE_K, K);
                _tile_dpbssd(5, 6, 7);
            }
            int32_t *c0 = ct, *c1 = ct + 256, *c2 = ct + 512,
                    *c3 = ct + 768, *c4 = ct + 1024, *c5 = ct + 1280;
            _tile_stored(0, c0, 64); _tile_stored(1, c1, 64);
            _tile_stored(2, c2, 64); _tile_stored(3, c3, 64);
            _tile_stored(4, c4, 64); _tile_stored(5, c5, 64);
            for (int m = 0; m < TILE_M; m++)
                for (int n = 0; n < TILE_N; n++)
                    y[(size_t)(m0 + m) * N + nb * TILE_N + n] =
                        (int64_t)c0[m * 16 + n]
                        + (((int64_t)c3[m * 16 + n] + c1[m * 16 + n]) << 8)
                        + (((int64_t)c4[m * 16 + n] + c2[m * 16 + n]) << 16)
                        + ((int64_t)c5[m * 16 + n] << 24);
        }
    }
}

/* ---------------- harness ---------------- */
static void split16_planes(const int16_t *v, uint8_t *lo, int8_t *hi,
                           size_t n) {
    for (size_t i = 0; i < n; i++) {
        lo[i] = (uint8_t)(v[i] & 0xFF);
        hi[i] = (int8_t)((v[i] - (v[i] & 0xFF)) >> 8);
    }
}

static double bench(void (*run)(void *), void *arg, double macs,
                    double target_s) {
    run(arg); /* warm */
    int reps = 1;
    double t0, dt;
    for (;;) {
        t0 = now_s();
        for (int r = 0; r < reps; r++) run(arg);
        dt = now_s() - t0;
        if (dt >= target_s || reps > (1 << 24)) break;
        reps = dt < 1e-3 ? reps * 32
                         : (int)(reps * (target_s * 1.3 / dt)) + 1;
    }
    return macs * reps / dt / 1e9;
}

/* closures via static context (single-threaded probe) */
static struct {
    const int16_t *a16, *b16, *apl, *aph;
    const int32_t *a24;
    const uint8_t *al, *p0, *p1;
    const int8_t *ah, *p2, *pbl, *pbh;
    int64_t *y, *tmp;
    int M, Mp, K, N, MB;
    int32_t *ct;
} g;
static void run_base16(void *_) { (void)_; base_i16(g.a16, g.b16, g.y, g.M, g.K, g.N, g.MB); }
static void run_base24(void *_) { (void)_; base_i24(g.apl, g.aph, g.b16, g.y, g.tmp, g.M, g.K, g.N, g.MB); }
static void run_amx16(void *_) { (void)_; amx_i16(g.al, g.ah, g.pbl, g.pbh, g.y, g.Mp, g.K, g.N, g.ct); }
static void run_amx24(void *_) { (void)_; amx_i24(g.p0, g.p1, g.p2, g.pbl, g.pbh, g.y, g.Mp, g.K, g.N, g.ct); }

static int check(const int64_t *cand, const int64_t *ref, int M, int N,
                 const char *tag) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            if (cand[(size_t)m * N + n] != ref[(size_t)m * N + n]) {
                printf("MISMATCH %s m=%d n=%d cand=%lld ref=%lld\n"
                       "FAIL bit-exact gate\n", tag, m, n,
                       (long long)cand[(size_t)m * N + n],
                       (long long)ref[(size_t)m * N + n]);
                return 1;
            }
    return 0;
}

int main(int argc, char **argv) {
    double target_s = argc > 1 ? atof(argv[1]) : 0.4;
    int amx_ok = has_amx_int8() && amx_request_permission();
    printf("== amx_attn_probe single-thread; q/k/v 15-bit balanced, "
           "p int24; amx-int8: %s ==\n",
           amx_ok ? "available+permitted" : "ABSENT (baselines only)");
    puts("case | shape MxKxN | kernel | verify | GMAC/s | vs-best-avx512");

    const int seqs[] = {256, 1024, 4096};
    const int dhs[] = {64, 128};
    /* worst-case allocation: seq x seq */
    size_t cap = (size_t)4096 * 4096;
    int16_t *A16 = aligned_alloc(64, cap * 2), *B16 = aligned_alloc(64, cap * 2);
    int16_t *APL = aligned_alloc(64, cap * 2), *APH = aligned_alloc(64, cap * 2);
    int32_t *A24 = aligned_alloc(64, cap * 4);
    uint8_t *AL = aligned_alloc(64, cap), *P0 = aligned_alloc(64, cap),
            *P1 = aligned_alloc(64, cap);
    int8_t *AH = aligned_alloc(64, cap), *P2 = aligned_alloc(64, cap);
    int8_t *BL = aligned_alloc(64, cap), *BH = aligned_alloc(64, cap);
    int8_t *PBL = aligned_alloc(64, cap), *PBH = aligned_alloc(64, cap);
    int64_t *Y = malloc(cap * 8), *T = malloc(cap * 8), *R = malloc(cap * 8);
    int32_t *CT = aligned_alloc(64, 6 * 256 * 4);
    if (!A16 || !B16 || !APL || !APH || !A24 || !AL || !P0 || !P1 || !AH
        || !P2 || !BL || !BH || !PBL || !PBH || !Y || !T || !R || !CT) {
        puts("FAIL alloc");
        return 1;
    }
    if (amx_ok) amx_configure();

    for (int ci = 0; ci < 3; ci++) {         /* 0=QK, 1=AV16, 2=AV24 */
        for (int si = 0; si < 3; si++) {
            for (int di = 0; di < (ci == 0 ? 2 : 1); di++) {
                int seq = seqs[si], dh = dhs[di];
                int M = seq, K = ci == 0 ? dh : seq,
                    N = ci == 0 ? seq : (ci == 1 ? dhs[1] : dhs[1]);
                int Mp = (M + 15) & ~15;
                const char *tag = ci == 0 ? "QK" : (ci == 1 ? "AV16" : "AV24");
                double macs = (double)M * K * N;

                /* operands: 15-bit balanced activations (width-15
                 * aligned-operand model); int24 for AV24 A-side */
                for (size_t i = 0; i < (size_t)Mp * K; i++)
                    A16[i] = i < (size_t)M * K
                        ? (int16_t)((uint64_t)rnd() % (1u << 15)) - (1 << 14)
                        : 0;
                for (size_t i = 0; i < (size_t)N * K; i++)
                    B16[i] = (int16_t)((uint64_t)rnd() % (1u << 15))
                             - (1 << 14);
                split16_planes(A16, AL, AH, (size_t)Mp * K);
                split16_planes(B16, (uint8_t *)BL, BH, (size_t)N * K);
                /* BL holds u8 low plane reinterpreted; pack both */
                double tp = now_s();
                pack_vnni(BL, PBL, K, N);
                pack_vnni(BH, PBH, K, N);
                double pack_s = now_s() - tp;

                if (ci == 2) {
                    for (size_t i = 0; i < (size_t)Mp * K; i++) {
                        int32_t v = i < (size_t)M * K
                            ? (int32_t)((uint64_t)rnd() % (1u << 24))
                              - (1 << 23) : 0;
                        A24[i] = v;
                        P0[i] = (uint8_t)(v & 0xFF);
                        P1[i] = (uint8_t)((v >> 8) & 0xFF);
                        P2[i] = (int8_t)((v - ((v >> 8) & 0xFF) * 256
                                          - (v & 0xFF)) >> 16);
                        int16_t pl = (int16_t)(((v + (1 << 14))
                                                & ((1 << 15) - 1))
                                               - (1 << 14));
                        APL[i] = pl;
                        APH[i] = (int16_t)((v - pl) >> 15);
                    }
                    ref_i24(A24, B16, R, M, K, N);
                } else {
                    ref_i16(A16, B16, R, M, K, N);
                }

                g.a16 = A16; g.b16 = B16; g.apl = APL; g.aph = APH;
                g.al = AL; g.ah = AH; g.p0 = P0; g.p1 = P1;
                g.p2 = P2; g.pbl = PBL; g.pbh = PBH;
                g.y = Y; g.tmp = T; g.M = M; g.Mp = Mp; g.K = K; g.N = N;
                g.ct = CT;

                double bbest = 0;
                int bmb = 0;
                for (int mbi = 0; mbi < 2; mbi++) {
                    g.MB = mbi ? 8 : 4;
                    memset(Y, 0, (size_t)M * N * 8);
                    if (ci == 2) run_base24(NULL); else run_base16(NULL);
                    if (check(Y, R, M, N, tag)) return 1;
                    double rate = bench(ci == 2 ? run_base24 : run_base16,
                                        NULL, macs, target_s);
                    if (rate > bbest) { bbest = rate; bmb = g.MB; }
                }
                printf("%s | %dx%dx%d | avx512-w16(mb%d) | exact | %8.2f "
                       "| 1.00x\n", tag, M, K, N, bmb, bbest);
                if (amx_ok) {
                    memset(Y, 0, (size_t)Mp * N * 8);
                    if (ci == 2) run_amx24(NULL); else run_amx16(NULL);
                    if (check(Y, R, M, N, tag)) return 1;
                    double rate = bench(ci == 2 ? run_amx24 : run_amx16,
                                        NULL, macs, target_s);
                    printf("%s | %dx%dx%d | amx-limb%d | exact | %8.2f | "
                           "%.2fx (B-pack %.3g ms, amortized)\n",
                           tag, M, K, N, ci == 2 ? 6 : 4, rate,
                           rate / bbest, pack_s * 1e3);
                }
                fflush(stdout);
            }
        }
    }
    if (amx_ok) amx_release();
    puts("probe done (claim class: kernel-microbench, synthetic operands, "
         "attention-SHAPED GEMMs only — no softmax, no model, not tok/s)");
    return 0;
}

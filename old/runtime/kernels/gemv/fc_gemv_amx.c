/* fc_gemv_amx.c — dq-amx: exact int8-limb tile GEMM on the AMX unit
 * (SPR tdpbssd/tdpbusd), the PREFILL/BATCH kernel of the dequant
 * family. Design: docs/amx-gemv-kernel-design.md; decision D-ardent-3
 * (job 1436703): AMX wins at n_tokens >= ~8 (2.1x) through prefill
 * (3.7-4.2x, jobs 1436226/1436703); single-token decode measured at
 * parity-or-loss, so per-token calls run the layer's int16 SIMD path
 * (fc_dq_wide16_rows, nplanes=1) — one kernel, two datapaths, both
 * bit-exact, selected by batch size (an adaptive set+policy in the
 * conformance sense; the .note says so).
 *
 * Datapath (proven: reference/v3/verify_int8_limb_gemm.py, exhaustive):
 *   w (dq cache, |w| <= FC_W_MAX=160) = w1*2^7 + w0, w0 in [-64,63],
 *     w1 in [-2,2] — two int8 limb planes, VNNI-packed at prepare().
 *   x (int16 gate) = xhi*2^8 + xlo, xlo u8 (tdpbusd's unsigned A),
 *     xhi s8 (tdpbssd).
 *   acc = P(xlo,w0) + P(xlo,w1)<<7 + P(xhi,w0)<<8 + P(xhi,w1)<<15
 * Per-pass int32 tile accumulators exact to K = 2^17 elements
 * (|product| < 2^14); recombination exact in int64.
 *
 * Paid-for gotchas honored here: gcc's _tile_* intrinsics are
 * token-pasting macros — tile numbers are BARE literals (job 1436700);
 * tile config is loaded and RELEASED inside every AMX call so no tile
 * state leaks into other code on the core (job 1436212 r1 finding).
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv_int.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

#include <immintrin.h>
#ifdef __linux__
#include <unistd.h>
#include <sys/syscall.h>
#endif

#define AMX_TM 16
#define AMX_TN 16
#define AMX_TK 64

/* ---------------------------------------------------- availability */
static void cpuid7(uint32_t sub, uint32_t out[4]) {
    __asm__ volatile("cpuid"
                     : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                     : "a"(7), "c"(sub));
}
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
static int amx_available(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    uint32_t r[4];
    cpuid7(0, r);
    int ok = !!(r[3] & (1u << 24)) && !!(r[3] & (1u << 25));
#ifdef __linux__
    if (ok)
        ok = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM,
                     XFEATURE_XTILEDATA) == 0;
#else
    ok = 0;   /* tile-data permission is a Linux XSTATE mechanism */
#endif
    return cached = ok;
}

/* ------------------------------------------------------ tile config */
typedef struct {
    uint8_t palette, start_row, rsvd[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) amx_tilecfg;

__attribute__((target("amx-tile")))
static void amx_cfg_load(void) {
    amx_tilecfg c;
    memset(&c, 0, sizeof c);
    c.palette = 1;
    for (int t = 0; t < 8; t++) { c.rows[t] = 16; c.colsb[t] = 64; }
    _tile_loadconfig(&c);
}
__attribute__((target("amx-tile")))
static void amx_cfg_release(void) { _tile_release(); }

/* ---------------------------------------------------------- state */
/* Wraps (does not embed) the shared dq cache, adding the two VNNI
 * limb-plane packs. Kp = K padded to AMX_TK, rows padded to AMX_TN;
 * pad weights are zero so padded lanes contribute nothing. */
typedef struct {
    void *dq;                 /* fc_dq_state, owned via fc_dq_* */
    int8_t *pk0, *pk1;        /* VNNI packs of w0 / w1 limb planes */
    uint32_t kp, rows_p;      /* padded K (elements) and rows */
} fc_amx_state;

static size_t amx_prepare_bytes(uint32_t n_rows, uint32_t n_chunks) {
    size_t kp = ((size_t)4 * n_chunks + AMX_TK - 1) & ~(size_t)(AMX_TK - 1);
    size_t rp = ((size_t)n_rows + AMX_TN - 1) & ~(size_t)(AMX_TN - 1);
    return fc_dq_prepare_bytes(n_rows, n_chunks) + 2 * kp * rp;
}

static int amx_prepare(const fcs_sym *syms, uint32_t n_rows,
                       uint32_t n_chunks, void **state, size_t *bytes) {
    fc_amx_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    size_t dq_bytes = 0;
    if (fc_dq_prepare(syms, n_rows, n_chunks, &st->dq, &dq_bytes) != 0) {
        free(st);
        return -1;
    }
    const fc_dq_state *dq = st->dq;
    size_t n = (size_t)4 * n_chunks;
    st->kp = (uint32_t)((n + AMX_TK - 1) & ~(size_t)(AMX_TK - 1));
    st->rows_p = (n_rows + AMX_TN - 1) & ~(uint32_t)(AMX_TN - 1);
    size_t pk_bytes = (size_t)st->kp * st->rows_p;
    st->pk0 = aligned_alloc(64, pk_bytes);
    st->pk1 = aligned_alloc(64, pk_bytes);
    if (!st->pk0 || !st->pk1) {
        free(st->pk0); free(st->pk1);
        fc_dq_release(st->dq); free(st);
        return -1;
    }
    /* VNNI layout per plane: tile (nb, kb) at
     * ((nb*kblks)+kb)*1024, row r byte 4*c+i = w_limb[row nb*16+c? ] —
     * see pack loop; rows/K beyond the real shape pack as zero. */
    int kblks = (int)(st->kp / AMX_TK);
    for (int plane = 0; plane < 2; plane++) {
        int8_t *out = plane ? st->pk1 : st->pk0;
        for (uint32_t nb = 0; nb < st->rows_p / AMX_TN; nb++)
            for (int kb = 0; kb < kblks; kb++) {
                int8_t *t = out + ((size_t)nb * kblks + kb) * (16 * 64);
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++)
                        for (int i = 0; i < 4; i++) {
                            uint32_t row = nb * AMX_TN + c;
                            size_t k = (size_t)kb * AMX_TK + 4 * r + i;
                            int16_t w = 0;
                            if (row < n_rows && k < n)
                                w = dq->w16[(size_t)row * dq->row_stride + k];
                            int8_t w0 = (int8_t)((((int)w + 64) & 127) - 64);
                            t[r * 64 + c * 4 + i] =
                                plane ? (int8_t)((w - w0) >> 7) : w0;
                        }
            }
    }
    *state = st;
    if (bytes) *bytes = dq_bytes + 2 * pk_bytes + sizeof *st;
    return 0;
}

static void amx_release_state(void *state) {
    fc_amx_state *st = state;
    if (!st) return;
    free(st->pk0);
    free(st->pk1);
    fc_dq_release(st->dq);
    free(st);
}

/* ------------------------------------------------ per-token paths */
/* Single-token gemv: the measured-good int16 SIMD path over the same
 * dq cache (D-ardent-3: decode stays vpmaddwd). One plane, plane-0
 * accumulators are the row sums. Out-of-gate -> int64 reference. */
static void amx_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1, const int32_t *x,
                     int64_t *acc, void *state, void *scratch) {
    fc_amx_state *st = state;
    int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);
    if (!x16) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    /* acc is the caller's [r0,r1) slice convention: plane-0 of the
     * wide16 form writes acc[p=0][r] = acc[r]. */
    fc_dq_wide16_rows(st->dq, n_rows, n_chunks, r0, r1, x16, 1, acc);
}

/* --------------------------------------------------- batched path */
/* Internal policy (measured, job 1436703): AMX from FC_AMX_MIN_BATCH
 * tokens (default 8; crossover ~4, 2.1x at 8); below that, loop the
 * int16 SIMD path per token. Both members of the set are bit-exact. */
static int amx_min_batch(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FC_AMX_MIN_BATCH");
        v = e && *e ? atoi(e) : 8;
        if (v < 1) v = 1;
    }
    return v;
}

__attribute__((target("amx-tile,amx-int8")))
static void amx_tiles_run(const fc_amx_state *st, const uint8_t *xlo,
                          const int8_t *xhi, uint32_t mp, uint32_t k_real,
                          uint32_t r0, uint32_t r1, uint32_t n_rows,
                          uint32_t n_tokens, int64_t *acc) {
    (void)k_real;
    int kblks = (int)(st->kp / AMX_TK);
    int32_t c00[256], c01[256], c10[256], c11[256];
    for (uint32_t m0 = 0; m0 < mp; m0 += AMX_TM) {
        for (uint32_t nb = r0 / AMX_TN; nb * AMX_TN < r1; nb++) {
            const int8_t *b0 = st->pk0 + (size_t)nb * kblks * (16 * 64);
            const int8_t *b1 = st->pk1 + (size_t)nb * kblks * (16 * 64);
            _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
            for (int kb = 0; kb < kblks; kb++) {
                _tile_loadd(5, b0 + (size_t)kb * (16 * 64), 64);
                _tile_loadd(6, b1 + (size_t)kb * (16 * 64), 64);
                _tile_loadd(4, xlo + (size_t)m0 * st->kp + kb * AMX_TK,
                            (int)st->kp);
                _tile_dpbusd(0, 4, 5);
                _tile_dpbusd(1, 4, 6);
                _tile_loadd(4, xhi + (size_t)m0 * st->kp + kb * AMX_TK,
                            (int)st->kp);
                _tile_dpbssd(2, 4, 5);
                _tile_dpbssd(3, 4, 6);
            }
            _tile_stored(0, c00, 64);
            _tile_stored(1, c01, 64);
            _tile_stored(2, c10, 64);
            _tile_stored(3, c11, 64);
            for (int m = 0; m < AMX_TM; m++) {
                uint32_t tok = m0 + m;
                if (tok >= n_tokens) break;
                for (int c = 0; c < AMX_TN; c++) {
                    uint32_t row = nb * AMX_TN + c;
                    if (row < r0 || row >= r1 || row >= n_rows) continue;
                    acc[(size_t)tok * n_rows + row] =
                          (int64_t)c00[m * 16 + c]
                        + ((int64_t)c01[m * 16 + c] << 7)
                        + ((int64_t)c10[m * 16 + c] << 8)
                        + ((int64_t)c11[m * 16 + c] << 15);
                }
            }
        }
    }
}

static int amx_gemv_batch_rows(void *state, uint32_t n_rows,
                               uint32_t n_chunks, uint32_t r0, uint32_t r1,
                               const int32_t *xb, uint32_t n_tokens,
                               int64_t *acc) {
    fc_amx_state *st = state;
    size_t n = (size_t)4 * n_chunks;
    /* int16 gate over the whole batch: any out-of-gate token means the
     * caller must run its own (reference) path — refuse honestly. */
    for (size_t i = 0; i < (size_t)n_tokens * n; i++)
        if (xb[i] >= FC_X_SAFE_MAX || xb[i] <= -FC_X_SAFE_MAX) return -1;

    if (n_tokens < (uint32_t)amx_min_batch() || !amx_available()) {
        /* small batch: the measured-better vpmaddwd path per token */
        int16_t *x16 = malloc(n * 2);
        int64_t *tmp = malloc((size_t)n_rows * 8);
        if (!x16 || !tmp) { free(x16); free(tmp); return -1; }
        for (uint32_t t = 0; t < n_tokens; t++) {
            for (size_t j = 0; j < n; j++)
                x16[j] = (int16_t)xb[(size_t)t * n + j];
            memset(tmp, 0, (size_t)n_rows * 8);
            if (fc_dq_wide16_rows(st->dq, n_rows, n_chunks, r0, r1,
                                  x16, 1, tmp) != 0) {
                free(x16); free(tmp); return -1;
            }
            for (uint32_t r = r0; r < r1; r++)
                acc[(size_t)t * n_rows + r] = tmp[r];
        }
        free(x16); free(tmp);
        return 0;
    }

    /* AMX path: split activations into u8/s8 planes, padded */
    uint32_t mp = (n_tokens + AMX_TM - 1) & ~(uint32_t)(AMX_TM - 1);
    uint8_t *xlo = aligned_alloc(64, (size_t)mp * st->kp);
    int8_t *xhi = aligned_alloc(64, (size_t)mp * st->kp);
    if (!xlo || !xhi) { free(xlo); free(xhi); return -1; }
    memset(xlo, 0, (size_t)mp * st->kp);
    memset(xhi, 0, (size_t)mp * st->kp);
    for (uint32_t t = 0; t < n_tokens; t++)
        for (size_t j = 0; j < n; j++) {
            int32_t v = xb[(size_t)t * n + j];
            uint8_t lo = (uint8_t)(v & 0xFF);
            xlo[(size_t)t * st->kp + j] = lo;
            xhi[(size_t)t * st->kp + j] = (int8_t)((v - lo) >> 8);
        }
    amx_cfg_load();
    amx_tiles_run(st, xlo, xhi, mp, (uint32_t)n, r0, r1, n_rows,
                  n_tokens, acc);
    amx_cfg_release();
    free(xlo);
    free(xhi);
    return 0;
}

const fc_kernel fc_kernel_dq_amx = {
    .name = "dq-amx",
    .isa = "amx",
    .family = "dequant-and-multiply",
    .note = "int8-limb tile GEMM (tdpbusd/tdpbssd, 4 passes, shifts "
            "0/7/8/15); batch>=FC_AMX_MIN_BATCH(8) on tiles, smaller "
            "batches + per-token gemv on the int16 SIMD path — an "
            "adaptive bit-exact set, policy = batch size (D-ardent-3)",
    .multiplier_free = 0,
    .rank = 25,             /* below dq-avx512: auto never prefers it;
                               the prefill path asks for it by name */
    .available = amx_available,
    .prepare_bytes = amx_prepare_bytes,
    .prepare = amx_prepare,
    .release = amx_release_state,
    .scratch_bytes = fc_dq_scratch,
    .gemv = amx_gemv,
    .gemv_batch_rows = amx_gemv_batch_rows,
    /* Residency (spec v4.9, declared 2026-09-06 when Snug took ownership
     * of dq-amx from the retired Ardent line): MATERIALIZED_DECODED/16.
     * Both datapaths hold a materialized weight form — the per-token path
     * streams the int16 dq cache (st->dq), the tile path streams VNNI
     * int8-limb packs (2 B/weight, no smaller than the int16 cache). The
     * decoded weights exist in memory; the tile advantage is compute
     * density at large M, not a residency change. (Hearty flagged the
     * 0/UNDECLARED gap; corrected here by the new owner.) */
    .residency = FC_RES_MATERIALIZED_DECODED,
    .residency_bits = 16,
};

#endif /* x86-64 gcc/clang */

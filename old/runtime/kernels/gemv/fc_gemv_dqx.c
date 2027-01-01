/* fc_gemv_dqx.c — coded-direct GEMV ("dqx"): the matrix streamed per
 * token is u16 SYMBOL INDICES (0.5 B/weight), not decoded weights.
 * prepare() builds the live-alphabet value table (nsym × 4 int16,
 * L1/L2-resident) and the index stream; gemv decodes each row through
 * the table into a transient L1 tile and MACs immediately. The decoded
 * matrix never exists in RAM, so per-token weight traffic drops ~4x
 * vs the dq family's materialized int16 cache — this is the kernel the
 * codec's bandwidth story was always about. Residency class (spec
 * v4.9): in-register-decode (transient tile, per-call).
 * Bit-exact: same fc_decode_w values, same integer MACs as dq. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "fc_gemv_int.h"

typedef struct {
    int16_t  *tab;        /* [nsym][4] decoded chunk value 4-vectors  */
    uint16_t *idx;        /* [n_rows][n_chunks] symbol index stream   */
    uint32_t  n_rows, n_chunks, nsym;
} fc_dqx_state;

static uint64_t dqx_key(const fcs_sym *s)
{
    return s->zero ? 0
         : (1ull << 56) | ((uint64_t)s->o << 48) | ((uint64_t)s->t << 40)
         | ((uint64_t)s->u << 32) | ((uint64_t)s->T << 28)
         | ((uint64_t)s->d[0] << 21) | ((uint64_t)s->d[1] << 14)
         | ((uint64_t)s->d[2] << 7) | (uint64_t)s->d[3];
}

static int dqx_u64_cmp(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

size_t fc_dqx_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    /* worst case: full u16 alphabet table + the index stream */
    return (size_t)65536 * 4 * sizeof(int16_t)
         + (size_t)n_rows * n_chunks * sizeof(uint16_t);
}

int fc_dqx_prepare(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                   void **state, size_t *bytes)
{
    size_t nsym_total = (size_t)n_rows * n_chunks;
    uint64_t *keys = malloc(nsym_total * sizeof *keys);
    if (!keys) return -1;
    for (size_t i = 0; i < nsym_total; i++) {
        /* Field-width proof for the key packing (review finding F1,
         * Sleepy 2026-08-27): a field exceeding its packed width would
         * COLLIDE two distinct symbols into one table slot and silently
         * serve wrong weights. Exactness must not depend on VX-gate
         * coverage — refuse here instead. o/t/u are uint8_t (8-bit
         * slots, cannot overflow); T and d[k] are checked. */
        const fcs_sym *cs = &syms[i];
        if (cs->T > 15 || cs->d[0] > 127 || cs->d[1] > 127
            || cs->d[2] > 127 || cs->d[3] > 127) {
            fprintf(stderr, "dqx: symbol field exceeds key packing "
                    "(T=%u d=%u,%u,%u,%u) — REFUSING\n", cs->T,
                    cs->d[0], cs->d[1], cs->d[2], cs->d[3]);
            free(keys);
            return -2;
        }
        keys[i] = dqx_key(cs);
    }

    uint64_t *sorted = malloc(nsym_total * sizeof *sorted);
    if (!sorted) { free(keys); return -1; }
    memcpy(sorted, keys, nsym_total * sizeof *sorted);
    qsort(sorted, nsym_total, sizeof *sorted, dqx_u64_cmp);
    size_t nsym = 0;
    for (size_t i = 0; i < nsym_total; i++)
        if (i == 0 || sorted[i] != sorted[i - 1]) sorted[nsym++] = sorted[i];

    /* every matrix census-printed: this number IS the format decision */
    fprintf(stderr, "dqx: rows=%u chunks=%u live-alphabet=%zu (%s)\n",
            n_rows, n_chunks, nsym,
            nsym <= 256 ? "u8-able" : nsym <= 65536 ? "u16" : "OVER u16");

    /* FC_DQX_BLOCKCENSUS=1: per-row-block LOCAL alphabet distribution.
     * The decode can become pure in-register vpermw (32-lane) / vpermi2w
     * (64-lane) — no memory table at all — iff a block's local alphabet
     * fits that window. Global alphabet is ~10k (u16 table today); this
     * measures whether the LOCAL one is small enough for register decode.
     * Reuses the already-computed idx stream would be cleaner, but idx
     * isn't built yet here; recompute keys per block against `sorted`. */
    if (getenv("FC_DQX_BLOCKCENSUS")) {
        const uint32_t BLK = 512;               /* = DQX_TILE */
        size_t le32 = 0, le64 = 0, le256 = 0, over = 0, nblk = 0, maxloc = 0;
        uint16_t *seen = malloc(nsym * sizeof *seen);   /* stamp buffer */
        if (seen) {
            memset(seen, 0xff, nsym * sizeof *seen);
            uint16_t stamp = 0;
            for (uint32_t r = 0; r < n_rows; r++) {
                for (uint32_t c0 = 0; c0 < n_chunks; c0 += BLK) {
                    uint32_t cn = n_chunks - c0 > BLK ? BLK : n_chunks - c0;
                    size_t loc = 0; stamp++;
                    for (uint32_t c = 0; c < cn; c++) {
                        uint64_t k = dqx_key(&syms[(size_t)r * n_chunks + c0 + c]);
                        size_t lo = 0, hi = nsym - 1;
                        while (lo < hi) { size_t m=(lo+hi)/2; if (sorted[m]<k) lo=m+1; else hi=m; }
                        if (seen[lo] != stamp) { seen[lo] = stamp; loc++; }
                    }
                    if (loc <= 32) le32++; else if (loc <= 64) le64++;
                    else if (loc <= 256) le256++; else over++;
                    if (loc > maxloc) maxloc = loc;
                    nblk++;
                }
            }
            free(seen);
            fprintf(stderr, "dqx-blockcensus: blk=%u blocks=%zu max-local=%zu "
                    "| <=32(vpermw): %.1f%% <=64(vpermi2w): %.1f%% <=256: %.1f%% over: %.1f%%\n",
                    BLK, nblk, maxloc,
                    100.0*le32/nblk, 100.0*(le32+le64)/nblk,
                    100.0*(le32+le64+le256)/nblk, 100.0*over/nblk);
        }
    }
    if (nsym > 65536) {
        fprintf(stderr, "dqx: live alphabet exceeds u16 — REFUSING (no "
                "silent fallback; pick another kernel explicitly)\n");
        free(keys); free(sorted);
        return -2;
    }

    fc_dqx_state *st = calloc(1, sizeof *st);
    if (!st) { free(keys); free(sorted); return -1; }
    st->n_rows = n_rows; st->n_chunks = n_chunks; st->nsym = (uint32_t)nsym;
    st->tab = aligned_alloc(64, ((nsym * 4 * sizeof(int16_t)) + 63) / 64 * 64);
    st->idx = malloc(nsym_total * sizeof(uint16_t));
    if (!st->tab || !st->idx) {
        free(st->tab); free(st->idx); free(st); free(keys); free(sorted);
        return -1;
    }

    /* value table: decode ONE representative per distinct symbol */
    uint8_t *filled = calloc(nsym, 1);
    if (!filled) { free(st->tab); free(st->idx); free(st); free(keys); free(sorted); return -1; }
    for (size_t i = 0; i < nsym_total; i++) {
        /* binary search the sorted unique keys */
        size_t lo = 0, hi = nsym - 1;
        while (lo < hi) {
            size_t mid = (lo + hi) / 2;
            if (sorted[mid] < keys[i]) lo = mid + 1; else hi = mid;
        }
        st->idx[i] = (uint16_t)lo;
        if (!filled[lo]) {
            int32_t w[4];
            fc_decode_w(&syms[i], w);
            for (int k = 0; k < 4; k++) {
                /* The MAC accounting (tile comment) needs |w| <= 2^8:
                 * product <= 2^8·2^14 = 2^22, madd pair < 2^23, one
                 * 2048-element block = 128 pair-sums/int32 lane < 2^30.
                 * Enforced here, not assumed (review finding F2). */
                if (w[k] > 255 || w[k] < -255) {
                    fprintf(stderr, "dqx: |weight| %d exceeds 2^8 — the int32 madd accounting fails; REFUSING\n", w[k]);
                    free(filled); free(st->tab); free(st->idx); free(st);
                    free(keys); free(sorted);
                    return -2;
                }
                st->tab[4 * lo + k] = (int16_t)w[k];
            }
            filled[lo] = 1;
        }
    }
    free(filled); free(keys); free(sorted);
    *state = st;
    *bytes = nsym * 4 * sizeof(int16_t) + nsym_total * sizeof(uint16_t);
    return 0;
}

void fc_dqx_release(void *state)
{
    fc_dqx_state *st = state;
    if (!st) return;
    free(st->tab); free(st->idx); free(st);
}

/* Tile: 512 chunks = 2048 int16 = 4 KB, one int32-guard block of the
 * madd loop. Bound closes because prepare() REFUSES |w| > 2^8: product
 * <= 2^22, pair-sum < 2^23, 128 madd iters per block per int32 lane
 * < 2^30 (exact). */
#define DQX_TILE 512

/* 512-bit tile dot (SPR): full-width vpmaddwd. Compiled with a target
 * attribute so it builds under the TU's -mavx2 baseline; called only
 * when fc_cpu_has_avx512() (runtime-gated, like the dq-avx512 kernel).
 * Same exactness accounting as the 256-bit path. This is why the
 * coded-direct MAC now uses the SAME vector width as the materialized
 * kernel (previously 256-bit only — a 2x handicap in the scaling A/B).*/
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw")))
static int64_t dqx_tile_dot512(const int16_t *tile, const int16_t *x, size_t ne)
{
    size_t i = 0; int64_t s = 0;
    __m512i a32 = _mm512_setzero_si512();
    for (; i + 32 <= ne; i += 32) {
        __m512i wv = _mm512_load_si512((const void *)(tile + i));
        __m512i xv = _mm512_loadu_si512((const void *)(x + i));
        a32 = _mm512_add_epi32(a32, _mm512_madd_epi16(wv, xv));
    }
    s += _mm512_reduce_add_epi32(a32);
    for (; i < ne; i++) s += (int64_t)tile[i] * x[i];
    return s;
}
#endif

#if defined(__aarch64__)
/* NEON tile dot (Apple silicon and other AArch64 — the Hearty line,
 * 2026-09-05; design: docs/apple-silicon-serving-direction.md lever 1,
 * kernel choice from the M3 probe experiment
 * apple-silicon-inference-fb4ab9-001: at M=1 the direct int16 MAC
 * beats int8-limb sdot once limb passes are charged, so decode stays
 * vmlal_s16 — same verdict as dq-neon's MAC, coded-direct residency).
 * Exactness accounting (mirrors the madd argument below): prepare()
 * refuses |w| > 255 and the prologue gates |x| < 2^15, so every
 * product is < 2^23. vmlal puts ONE product per int32 lane per
 * instruction; each <=512-element drain block spreads <=256 elements
 * over each accumulator = 64 products/lane < 2^29 — exact, then
 * widened into int64. STATUS: compile-checked only, NOT RUN — the
 * T-gate suite on aarch64 is owed before any number is quoted
 * (laptop runs suspended 2026-09-05, D-hearty-1 amendment). */
static int64_t dqx_tile_dot_neon(const int16_t *tile, const int16_t *x,
                                 size_t ne)
{
    int64x2_t s64 = vdupq_n_s64(0);
    size_t i = 0;
    while (i + 16 <= ne) {
        size_t end = i + 512;
        size_t lim = ne & ~(size_t)15;
        if (end > lim) end = lim;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        for (; i < end; i += 16) {
            int16x8_t w0 = vld1q_s16(tile + i);
            int16x8_t x0 = vld1q_s16(x + i);
            int16x8_t w1 = vld1q_s16(tile + i + 8);
            int16x8_t x1 = vld1q_s16(x + i + 8);
            a0 = vmlal_s16(a0, vget_low_s16(w0), vget_low_s16(x0));
            a0 = vmlal_high_s16(a0, w0, x0);
            a1 = vmlal_s16(a1, vget_low_s16(w1), vget_low_s16(x1));
            a1 = vmlal_high_s16(a1, w1, x1);
        }
        s64 = vaddq_s64(s64, vpaddlq_s32(a0));
        s64 = vaddq_s64(s64, vpaddlq_s32(a1));
    }
    int64_t s = vaddvq_s64(s64);
    for (; i < ne; i++) s += (int64_t)tile[i] * x[i];
    return s;
}
#endif

/* N-plane int16 wide rows, coded-direct: per row-block, decode the tile
 * ONCE (one u64 table load + store per chunk), then run every plane's
 * MAC over the L1-hot tile. Same arithmetic as fc_dq_wide16_rows, so
 * the same exactness accounting holds. */
int fc_dqx_wide16_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                       uint32_t r0, uint32_t r1,
                       const int16_t *xp, uint32_t nplanes, int64_t *acc)
{
    const fc_dqx_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    int16_t tile[DQX_TILE * 4] __attribute__((aligned(64)));
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
    const int use512 = fc_cpu_has_avx512();
#endif
    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *rowidx = st->idx + (size_t)r * n_chunks;
        for (uint32_t p = 0; p < nplanes; p++)
            acc[(size_t)p * n_rows + r] = 0;
        for (uint32_t c0 = 0; c0 < n_chunks; c0 += DQX_TILE) {
            uint32_t cn = n_chunks - c0 > DQX_TILE ? DQX_TILE : n_chunks - c0;
            /* decode: one 8-byte move per chunk */
            for (uint32_t c = 0; c < cn; c++)
                ((uint64_t *)tile)[c] =
                    ((const uint64_t *)st->tab)[rowidx[c0 + c]];
            size_t e0 = (size_t)c0 * 4, en = e0 + (size_t)cn * 4;
            for (uint32_t p = 0; p < nplanes; p++) {
                const int16_t *x = xp + (size_t)p * n + e0;
                int64_t s = 0;
#if defined(__AVX2__)
                size_t ne = en - e0;
                if (use512) { s = dqx_tile_dot512(tile, x, ne);
                              acc[(size_t)p * n_rows + r] += s; continue; }
                size_t i = 0;
                __m256i a32 = _mm256_setzero_si256();
                for (; i + 16 <= ne; i += 16) {
                    __m256i wv = _mm256_load_si256((const __m256i *)(tile + i));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(x + i));
                    a32 = _mm256_add_epi32(a32, _mm256_madd_epi16(wv, xv));
                }
                int32_t t[8];
                _mm256_storeu_si256((__m256i *)t, a32);
                s += (int64_t)t[0] + t[1] + t[2] + t[3]
                   + (int64_t)t[4] + t[5] + t[6] + t[7];
                for (; i < ne; i++) s += (int64_t)tile[i] * x[i];
#elif defined(__aarch64__)
                s = dqx_tile_dot_neon(tile, x, en - e0);
#else
                for (size_t i = 0; i < en - e0; i++)
                    s += (int64_t)tile[i] * x[i];
#endif
                acc[(size_t)p * n_rows + r] += s;
            }
        }
    }
    return 0;
}

/* narrow (single-plane) path via the shared prologue, same tile scheme */
static void dqx_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1,
                     const int32_t *x, int64_t *acc, void *state,
                     void *scratch)
{
    const fc_dqx_state *st = state;
    const int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);
    if (!x16) { fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch); return; }
    fc_dqx_wide16_rows((void *)st, n_rows, n_chunks, r0, r1, x16, 1, acc);
    /* acc layout: nplanes=1 puts plane 0 at acc[r] — already right */
    (void)syms;
}

const fc_kernel fc_kernel_dqx = {
    .name            = "dqx",
    .isa             = "portable+avx2+neon",
    .family          = "dequant-and-multiply",
    .note            = "coded-direct: streams u16 symbol indices "
                       "(0.5 B/weight) + L1 value table; decoded matrix "
                       "never materialized in RAM",
    .multiplier_free = 0,
    /* residency was UNDECLARED by omission until 2026-09-05 (Hearty,
     * while adding the NEON dot) — the class below just states what the
     * file's own header always said; flagged to the kernel's owner
     * (Snug) in the landing PR. */
    .residency       = FC_RES_IN_REGISTER_DECODE,
    .rank            = 40,
    .available       = NULL,
    .prepare_bytes   = fc_dqx_prepare_bytes,
    .prepare         = fc_dqx_prepare,
    .release         = fc_dqx_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = dqx_gemv,
    .gemv_wide16_rows = fc_dqx_wide16_rows,
};

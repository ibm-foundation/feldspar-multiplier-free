/* fc_gemv_dq.c — dequantize-and-multiply datapath, portable C, plus the
 * decoded-weight cache the vector variants share.
 *
 * CONFORMANCE (spec v4.4 sec 1, CLAUDE.md rule 4): this family multiplies.
 * That costs it the `multiplier_free` claim and NOTHING else — the
 * dequantisation is exact, not a rounding, so the accumulators are
 * int64-identical to `ref`. Nothing is snapped; this is not a lossy
 * fallback and must not be quoted as one.
 *
 * What "dequantise" means here: fc_decode_w turns a symbol into its
 * explicit integer 4-vector w = 2 * 2^o * V, so the chunk contribution is
 * the plain integer dot product sum_i w_i x_i. |w_i| <= FC_W_MAX and
 * |x_i| < 2^15 under the gate, so both operands are int16 and the whole
 * GEMV becomes the integer dot product every ISA has a wide instruction
 * for (SDOT/VNNI/vec_msum/...). That is the honest reason this family
 * exists: it is the arm that vectorises best, and the comparison against
 * the multiplier-free arm is only meaningful if both are bit-exact.
 *
 * MEMORY, stated plainly: the cache is 8 bytes per coded chunk. Against
 * the PACKED stream on disk (1.0-2.0 bytes/chunk at C0-C4) that is a 4-8x
 * blowup. Against the in-memory fcs_sym array the engine already holds
 * (9 bytes/chunk) it is slightly SMALLER. Both numbers are true; quote
 * the one that matches what you are comparing. fc_kctx_bytes reports it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "fc_gemv_int.h"

/* Rows start 64-byte aligned so the vector kernels can use aligned loads
 * and never straddle a row boundary mid-vector. */
#define FC_DQ_ALIGN_ELEMS 32          /* 64 bytes / sizeof(int16_t) */

static size_t dq_row_stride(uint32_t n_chunks)
{
    size_t n = (size_t)n_chunks * 4;
    return (n + FC_DQ_ALIGN_ELEMS - 1) / FC_DQ_ALIGN_ELEMS * FC_DQ_ALIGN_ELEMS;
}

size_t fc_dq_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return (size_t)n_rows * dq_row_stride(n_chunks) * sizeof(int16_t);
}

static int dq_census_cmp(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

int fc_dq_prepare(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                  void **state, size_t *bytes)
{
    fc_dq_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    st->n_rows = n_rows;
    st->n_chunks = n_chunks;
    st->row_stride = dq_row_stride(n_chunks);

    size_t n = (size_t)n_rows * st->row_stride;
    size_t nb = n * sizeof(int16_t);
#if defined(_ISOC11_SOURCE) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L)
    st->w16 = aligned_alloc(64, (nb + 63) / 64 * 64);
#else
    st->w16 = malloc(nb);
#endif
    if (!st->w16) { free(st); return -1; }
    memset(st->w16, 0, nb);

    /* FC_DQ_CENSUS=1: live chunk-symbol alphabet per matrix (u8 vs u16
     * index-stream decision for the coded-direct kernel). */
    if (getenv("FC_DQ_CENSUS")) {
        size_t nsym = (size_t)n_rows * n_chunks;
        uint64_t *keys = malloc(nsym * sizeof *keys);
        if (keys) {
            for (size_t i = 0; i < nsym; i++) {
                const fcs_sym *sy = &syms[i];
                keys[i] = sy->zero ? 0
                        : (1ull << 56) | ((uint64_t)sy->o << 48)
                        | ((uint64_t)sy->t << 40) | ((uint64_t)sy->u << 32)
                        | ((uint64_t)sy->T << 28) | ((uint64_t)sy->d[0] << 21)
                        | ((uint64_t)sy->d[1] << 14) | ((uint64_t)sy->d[2] << 7)
                        | (uint64_t)sy->d[3];
            }
            qsort(keys, nsym, sizeof *keys, dq_census_cmp);
            size_t distinct = nsym ? 1 : 0;
            for (size_t i = 1; i < nsym; i++)
                if (keys[i] != keys[i - 1]) distinct++;
            fprintf(stderr, "dq-census: rows=%u chunks=%u syms=%zu distinct=%zu (index: %s)\n",
                    n_rows, n_chunks, nsym, distinct,
                    distinct <= 256 ? "u8" : distinct <= 65536 ? "u16" : ">u16");
            free(keys);
        }
    }
    /* prepare() decodes the WHOLE matrix once, at load: it is not the
     * per-call row range. Threads later share this cache read-only. */
    for (uint32_t r = 0; r < n_rows; r++) {
        int16_t *dst = st->w16 + (size_t)r * st->row_stride;
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        for (uint32_t c = 0; c < n_chunks; c++) {
            int32_t w[4];
            fc_decode_w(&row[c], w);
            /* If this ever trips, FC_W_MAX and the int16 cache are wrong
             * together — fail loudly rather than truncate a weight. */
            for (int i = 0; i < 4; i++) {
                if (w[i] > 32767 || w[i] < -32768) { fc_dq_release(st); return -2; }
                dst[4 * (size_t)c + i] = (int16_t)w[i];
            }
        }
    }
    *state = st;
    *bytes = nb;
    return 0;
}

void fc_dq_release(void *state)
{
    fc_dq_state *st = state;
    if (!st) return;
    free(st->w16);
    free(st);
}

/* Scratch: the narrowed int16 activation, or the full ladder when the
 * out-of-gate fallback runs — whichever is larger. */
size_t fc_dq_scratch(uint32_t n_rows, uint32_t n_chunks)
{
    (void)n_rows;
    size_t x16 = dq_row_stride(n_chunks) * sizeof(int16_t);
    size_t ladder = (size_t)n_chunks * FCS_LADDER_LEVELS * 4 * sizeof(int32_t);
    return x16 > ladder ? x16 : ladder;
}

int16_t *fc_dq_prologue(uint32_t n_chunks, const int32_t *x, void *scratch)
{
    if (fc_absmax(x, (size_t)n_chunks * 4) >= FC_X_SAFE_MAX) return NULL;
    int16_t *x16 = scratch;
    size_t n = (size_t)n_chunks * 4;
    for (size_t i = 0; i < n; i++) x16[i] = (int16_t)x[i];
    /* zero the alignment tail so vector kernels may read past n */
    size_t stride = dq_row_stride(n_chunks);
    for (size_t i = n; i < stride; i++) x16[i] = 0;
    return x16;
}

void fc_dq_fallback(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                    void *scratch)
{
    fc_gemv_ref_raw(syms, n_rows, n_chunks, r0, r1, x, acc, NULL, scratch);
}

/* Wide (4-limb) rows over the decoded int16 cache: the exact-profile
 * core's CPU fast path. Branch-free int64 MACs; products <= 2^38 and a
 * row sums in < 2^52, so int64 is exact. Shared by the whole dq family
 * (one cache layout). Auto-vectorizes; correctness is what T8 checks. */
int fc_dq_wide_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x4, int64_t *acc4)
{
    const fc_dq_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    const int32_t *p0 = x4, *p1 = x4 + n, *p2 = x4 + 2 * n, *p3 = x4 + 3 * n;
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * st->row_stride;
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (size_t i = 0; i < n; i++) {
            int64_t wi = w[i];
            a0 += wi * p0[i];
            a1 += wi * p1[i];
            a2 += wi * p2[i];
            a3 += wi * p3[i];
        }
        acc4[r] = a0;
        acc4[n_rows + r] = a1;
        acc4[2 * (size_t)n_rows + r] = a2;
        acc4[3 * (size_t)n_rows + r] = a3;
    }
    return 0;
}

/* N-plane int16 wide rows: the SIMD form of the exact-profile fast
 * path. Weights stream ONCE per row; each 15-bit activation plane
 * rides the int16 multiply-accumulate units. Exactness accounting:
 * |w| <= 160 < 2^8, |plane| <= 2^14, so a vpmaddwd lane (two products
 * summed) is < 2^23; a 2048-element block accumulates 128 such lanes
 * per int32 slot: < 2^30, exact. Blocks widen into int64: a full row
 * (< 2^25 elements by the dispatcher's refusal) sums < 2^47, exact.
 * Portable loop is the same arithmetic without the lane structure. */
int fc_dq_wide16_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                      uint32_t r0, uint32_t r1,
                      const int16_t *xp, uint32_t nplanes, int64_t *acc)
{
    const fc_dq_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * st->row_stride;
        for (uint32_t p = 0; p < nplanes; p++) {
            const int16_t *x = xp + (size_t)p * n;
            int64_t s = 0;
#if defined(__AVX2__)
            size_t i = 0;
            while (i < n) {
                size_t end = n - i > 2048 ? i + 2048 : n;
                __m256i a32 = _mm256_setzero_si256();
                for (; i + 16 <= end; i += 16) {
                    __m256i wv = _mm256_loadu_si256((const __m256i *)(w + i));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(x + i));
                    a32 = _mm256_add_epi32(a32, _mm256_madd_epi16(wv, xv));
                }
                int32_t t[8];
                _mm256_storeu_si256((__m256i *)t, a32);
                s += (int64_t)t[0] + t[1] + t[2] + t[3]
                   + (int64_t)t[4] + t[5] + t[6] + t[7];
                for (; i < end; i++) s += (int64_t)w[i] * x[i];
            }
#else
            for (size_t i = 0; i < n; i++) s += (int64_t)w[i] * x[i];
#endif
            acc[(size_t)p * n_rows + r] = s;
        }
    }
    return 0;
}

/* ------------------------------------------------------------- portable */

static void dq_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x, int64_t *acc, void *state,
                    void *scratch)
{
    const fc_dq_state *st = state;
    const int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);
    if (!x16) { fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch); return; }

    size_t n = (size_t)n_chunks * 4;
    for (uint32_t r = r0; r < r1; r++) {
        const int16_t *w = st->w16 + (size_t)r * st->row_stride;
        int64_t a = 0;
        for (size_t i = 0; i < n; i++) a += (int32_t)w[i] * (int32_t)x16[i];
        acc[r] = a;
    }
}

const fc_kernel fc_kernel_dq = {
    .name            = "dq",
    .isa             = "portable",
    .family          = "dequant-and-multiply",
    .note            = "symbols decoded once to exact int16 4-vectors; "
                       "integer multiply-accumulate, bit-exact vs ref",
    .multiplier_free = 0, .residency = FC_RES_MATERIALIZED_DECODED, .residency_bits = 16,
    .rank            = 5,
    .available       = NULL,
    .prepare_bytes   = fc_dq_prepare_bytes,
    .prepare         = fc_dq_prepare,
    .release         = fc_dq_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = dq_gemv,
    .gemv_wide_rows  = fc_dq_wide_rows,
    .gemv_wide16_rows = fc_dq_wide16_rows,
};

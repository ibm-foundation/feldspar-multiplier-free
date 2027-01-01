/* fc_gemv_pk.c — the pk packed form on the CPU: dequant-and-multiply at
 * the §6 fixed-width weight traffic (1.75-4 bits/weight in memory).
 *
 * WHY (stated honestly): on high-bandwidth server CPUs the decoded
 * int16 cache (dq/dq-neon/dq-avx2) is faster — decode costs cycles and
 * a fat memory system hides the cache's 16 bits/weight. The pk form
 * wins where bandwidth per core is scarce (Apple silicon, edge) and
 * everywhere on FOOTPRINT: a 3B model serves from ~1.7 GiB resident
 * instead of ~7 GiB. Same packed buffers, same profile tables, same
 * bit layout as dq-cuda-pk (fc_gemv_pkpack.c).
 *
 * Kernels: "pk" (portable scalar) and "pk-neon" (aarch64: decode a
 * 256-chunk tile into int16, then vmlal dot — the dq-neon inner shape).
 * Bit-exact vs ref like every registered kernel; out-of-gate calls
 * defer to the int64 reference.
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv_int.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#define PK_TILE 256                     /* chunks per decode tile */

typedef struct {
    fc_pk_pack_t p;
    uint32_t n_rows, n_chunks;
} pk_state;

static size_t pk_cpu_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return (size_t)n_rows * (((size_t)n_chunks * 2 + 7 + 3) & ~(size_t)3)
           + (size_t)n_rows * 6 + fc_pk_tables_total() * 8;
}

static int pk_cpu_prepare(const fcs_sym *syms, uint32_t n_rows,
                          uint32_t n_chunks, void **state, size_t *bytes)
{
    pk_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    st->n_rows = n_rows;
    st->n_chunks = n_chunks;
    if (fc_pk_pack(syms, n_rows, n_chunks, &st->p)) { free(st); return -2; }
    *state = st;
    *bytes = st->p.pk_bytes + (size_t)n_rows * 6 + st->p.tab_elems * 8;
    return 0;
}

static void pk_cpu_release(void *state)
{
    pk_state *st = state;
    if (!st) return;
    fc_pk_pack_free(&st->p);
    free(st);
}

/* scratch: int16 x (dq layout) + one decode tile */
static size_t pk_cpu_scratch(uint32_t n_rows, uint32_t n_chunks)
{
    return fc_dq_scratch(n_rows, n_chunks)
           + (size_t)PK_TILE * 4 * sizeof(int16_t) + 64;
}

static void pk_gemv_portable(const fcs_sym *syms, uint32_t n_rows,
                             uint32_t n_chunks, uint32_t r0, uint32_t r1,
                             const int32_t *x, int64_t *acc, void *state,
                             void *scratch)
{
    pk_state *st = state;
    if (fc_absmax(x, (size_t)n_chunks * 4) >= FC_X_SAFE_MAX) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t meta = st->p.rowmeta[r];
        uint32_t w = meta & 255u;
        const int16_t *tab = st->p.tables + 4u * st->p.tab_off[meta >> 8];
        const uint8_t *base = st->p.pk + st->p.rowoff[r];
        int64_t a64 = 0;
        int32_t a32 = 0;
        for (uint32_t c = 0; c < n_chunks; c++) {
            uint64_t bit = (uint64_t)c * w;
            const uint8_t *p = base + (bit >> 3);
            uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                       | ((uint32_t)p[2] << 16);
            uint32_t id = (v >> (bit & 7u)) & ((1u << w) - 1u);
            const int16_t *wp = tab + 4u * id;
            const int32_t *xc = x + 4u * c;
            a32 += wp[0] * xc[0] + wp[1] * xc[1]
                 + wp[2] * xc[2] + wp[3] * xc[3];
            if ((c & 31u) == 31u) { a64 += a32; a32 = 0; }
        }
        acc[r] = a64 + a32;
    }
}

/* Wide (4-limb) rows over the packed form: same contract as
 * fc_dq_wide_rows at pk's resident footprint. */
static int pk_wide_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                        uint32_t r0, uint32_t r1,
                        const int32_t *x4, int64_t *acc4)
{
    pk_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    const int32_t *p0 = x4, *p1 = x4 + n, *p2 = x4 + 2 * n, *p3 = x4 + 3 * n;
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t meta = st->p.rowmeta[r];
        uint32_t w = meta & 255u;
        const int16_t *tab = st->p.tables + 4u * st->p.tab_off[meta >> 8];
        const uint8_t *base = st->p.pk + st->p.rowoff[r];
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint32_t c = 0; c < n_chunks; c++) {
            uint64_t bit = (uint64_t)c * w;
            const uint8_t *q = base + (bit >> 3);
            uint32_t v = (uint32_t)q[0] | ((uint32_t)q[1] << 8)
                       | ((uint32_t)q[2] << 16);
            uint32_t id = (v >> (bit & 7u)) & ((1u << w) - 1u);
            const int16_t *wp = tab + 4u * id;
            const size_t j = 4u * (size_t)c;
            for (int i = 0; i < 4; i++) {
                int64_t wi = wp[i];
                a0 += wi * p0[j + i];
                a1 += wi * p1[j + i];
                a2 += wi * p2[j + i];
                a3 += wi * p3[j + i];
            }
        }
        acc4[r] = a0;
        acc4[n_rows + r] = a1;
        acc4[2 * (size_t)n_rows + r] = a2;
        acc4[3 * (size_t)n_rows + r] = a3;
    }
    return 0;
}

const fc_kernel fc_kernel_pk = {
    .name            = "pk",
    .isa             = "portable",
    .family          = "dequant-and-multiply",
    .note            = "per-row bit-packed §6-width ids decoded in the "
                       "inner loop (1.75-4 bits/weight resident and "
                       "streamed); ~1 MiB profile tables; bit-exact",
    .multiplier_free = 0,
    .rank            = 4,
    .available       = NULL,
    .prepare_bytes   = pk_cpu_prepare_bytes,
    .prepare         = pk_cpu_prepare,
    .release         = pk_cpu_release,
    .scratch_bytes   = pk_cpu_scratch,
    .gemv            = pk_gemv_portable,
    .gemv_wide_rows  = pk_wide_rows,
};

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)

static void pk_gemv_neon(const fcs_sym *syms, uint32_t n_rows,
                         uint32_t n_chunks, uint32_t r0, uint32_t r1,
                         const int32_t *x, int64_t *acc, void *state,
                         void *scratch)
{
    pk_state *st = state;
    int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);
    if (!x16) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    int16_t *tile = (int16_t *)((char *)scratch
                    + fc_dq_scratch(st->n_rows, n_chunks));
    tile = (int16_t *)(((uintptr_t)tile + 15) & ~(uintptr_t)15);
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t meta = st->p.rowmeta[r];
        uint32_t w = meta & 255u;
        const int16_t *tab = st->p.tables + 4u * st->p.tab_off[meta >> 8];
        const uint8_t *base = st->p.pk + st->p.rowoff[r];
        int64x2_t a64 = vdupq_n_s64(0);
        int64_t a64_rest = 0;
        for (uint32_t c0 = 0; c0 < n_chunks; c0 += PK_TILE) {
            uint32_t nc = n_chunks - c0;
            if (nc > PK_TILE) nc = PK_TILE;
            /* decode tile: 8 bytes (one chunk's int16x4) per copy */
            for (uint32_t c = 0; c < nc; c++) {
                uint64_t bit = (uint64_t)(c0 + c) * w;
                const uint8_t *p = base + (bit >> 3);
                uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                           | ((uint32_t)p[2] << 16);
                uint32_t id = (v >> (bit & 7u)) & ((1u << w) - 1u);
                memcpy(tile + 4u * c, tab + 4u * id, 8);
            }
            /* dot tile vs x16 block, vmlal pairs, widen per tile */
            const int16_t *xb = x16 + 4u * c0;
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
            uint32_t n = nc * 4u, i = 0;
            for (; i + 16 <= n; i += 16) {
                int16x8_t wa = vld1q_s16(tile + i);
                int16x8_t wb = vld1q_s16(tile + i + 8);
                int16x8_t xa = vld1q_s16(xb + i);
                int16x8_t xc = vld1q_s16(xb + i + 8);
                s0 = vmlal_s16(s0, vget_low_s16(wa), vget_low_s16(xa));
                s0 = vmlal_high_s16(s0, wa, xa);
                s1 = vmlal_s16(s1, vget_low_s16(wb), vget_low_s16(xc));
                s1 = vmlal_high_s16(s1, wb, xc);
            }
            int32_t rest = 0;
            for (; i < n; i++) rest += (int32_t)tile[i] * (int32_t)xb[i];
            a64 = vpadalq_s32(a64, s0);
            a64 = vpadalq_s32(a64, s1);
            a64_rest += rest;
        }
        acc[r] = vgetq_lane_s64(a64, 0) + vgetq_lane_s64(a64, 1) + a64_rest;
    }
}

const fc_kernel fc_kernel_pk_neon = {
    .name            = "pk-neon",
    .isa             = "neon",
    .family          = "dequant-and-multiply",
    .note            = "pk packed form, 256-chunk decode tiles + vmlal "
                       "dot; the low-footprint serving kernel for "
                       "bandwidth-lean machines; bit-exact",
    .multiplier_free = 0,
    .rank            = 6,
    .available       = fc_cpu_has_neon,
    .prepare_bytes   = pk_cpu_prepare_bytes,
    .prepare         = pk_cpu_prepare,
    .release         = pk_cpu_release,
    .scratch_bytes   = pk_cpu_scratch,
    .gemv            = pk_gemv_neon,
    .gemv_wide_rows  = pk_wide_rows,
};

#endif /* NEON */

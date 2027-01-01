/* fc_gemv_trit.c — the ternary tensor-class profile kernels (FC_CODE_TRIT):
 * the trit reference and the unpacked-plane state. The vector select-add
 * kernels live in fc_gemv_trit_simd.c (freestanding TU, cross-compiled by
 * `make portability`).
 *
 * Profile: fspec3/ternary.py; design note
 * docs/feldspar-ternary-profile-design-v0_1.md; proposal v0.1 (2026-08-19).
 *
 * The exact integer every kernel of this code computes, for a row of n_w
 * weights whose depth-d NAF trit strings are t1 (plane 1) and t2 (plane
 * 2, all zero on a depth-1 row):
 *
 *     acc2[r] = sum_i x_i * (2 t1_i + t2_i)                          (exact)
 *
 * The weight-side product is SIGN-SELECT-AND-ADD: a trit of +1 passes x,
 * -1 negates it, 0 skips it; plane 2 carries weight 1/2, absorbed by
 * doubling plane 1 instead. No multiplier anywhere: family
 * "ternary-select-add", multiplier_free = 1 for every kernel of this code.
 * (Proposal sec 2.3: the one-trit special case of the exact CSD product
 * the codec spec already pins for the gate, v4.4 sec 14, and a strict
 * subset of the select-add fabric.)
 *
 * Datapaths, one answer:
 *   trit-ref   packed planes as read (five trits per byte), decoded through
 *              the 243-entry table, scalar int64. Zero precompute. The
 *              normative trit reference (runtime/codec/fcs_kernel.c
 *              fcs_trit_row_dot2) row by row.
 *   trit-sa    portable C select-add over unpacked int8 planes
 *              (fc_gemv_trit_simd.c): branch-free compare/and/add that the
 *              compiler vectorizes for whatever ISA it targets — measured
 *              here on the M3, compiled-for-target on x86 (AVX2, AVX-512).
 *   trit-neon  the same select-add in NEON intrinsics (fc_gemv_trit_simd.c).
 *
 * MEMORY, stated plainly: the unpacked state is 1 byte per weight per
 * plane, 5x the packed plane bytes (1.6 bits/weight/plane on disk);
 * fc_kctx_bytes reports it, and the FC_MAX_PRECOMPUTE_MB budget refuses a
 * ruinous allocation before making it, naming trit-ref as the zero-
 * precompute alternative.
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv_int.h"

void fc_gemv_trit_ref_raw(const fc_trit_mat *m, uint32_t r0, uint32_t r1,
                          const int32_t *x, int64_t *acc, void *state,
                          void *scratch)
{
    (void)state; (void)scratch;
    uint32_t n_w = 4u * m->n_chunks;
    for (uint32_t r = r0; r < r1; r++)
        acc[r] = fcs_trit_row_dot2(fc_trit_row(m, r, 0), fc_trit_row(m, r, 1),
                                   n_w, x);
}

const fc_kernel fc_kernel_trit_ref = {
    .name = "trit-ref", .isa = "portable", .family = "ternary-select-add",
    .note = "packed trit planes, table decode, scalar int64 sign-select-add "
            "(the trit reference)",
    .multiplier_free = 1, .residency = FC_RES_LADDER, .rank = 5, .available = NULL, .code = FC_CODE_TRIT,
    .gemv_trit = fc_gemv_trit_ref_raw,
};

/* --------------------------------------------------- unpacked-plane state */

static size_t sa_stride(uint32_t n_w) { return (n_w + 63) / 64 * 64; }

size_t fc_trit_prepare_bytes(const fc_trit_mat *m)
{
    return (size_t)m->n_rows * m->dmax * sa_stride(4u * m->n_chunks);
}

int fc_trit_prepare(const fc_trit_mat *m, void **state, size_t *bytes)
{
    fc_trit_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    st->n_rows = m->n_rows; st->n_w = 4u * m->n_chunks; st->dmax = m->dmax;
    st->stride = sa_stride(st->n_w);
    size_t nb = (size_t)st->n_rows * st->dmax * st->stride;
    st->t = calloc(nb ? nb : 1, 1);
    if (!st->t) { free(st); return -1; }
    const int8_t (*T)[5] = fcs_trit_table();
    for (uint32_t r = 0; r < st->n_rows; r++) {
        for (unsigned k = 0; k < st->dmax; k++) {
            const uint8_t *run = fc_trit_row(m, r, k);
            if (!run) continue;               /* absent plane stays zero */
            int8_t *dst = st->t + ((size_t)r * st->dmax + k) * st->stride;
            for (uint32_t i = 0; i < st->n_w; i++)
                dst[i] = T[run[i / 5]][i % 5];
        }
    }
    *state = st;
    *bytes = nb + sizeof *st;
    return 0;
}

void fc_trit_release(void *state)
{
    fc_trit_state *st = state;
    if (!st) return;
    free(st->t);
    free(st);
}

size_t fc_trit_scratch(const fc_trit_mat *m) { (void)m; return 0; }

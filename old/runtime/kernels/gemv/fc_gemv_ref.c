/* fc_gemv_ref.c — the normative reference datapath, plus the symbol
 * decode every other kernel is checked against.
 *
 * This kernel is deliberately the dumb one: it calls fcs_ladder and
 * fcs_chunk_dot2 from runtime/codec unchanged, so "bit-exact
 * against ref" means "bit-exact against the code the golden vectors were
 * verified with". Nothing here is allowed to get clever.
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv.h"

/* ---------------------------------------------------------------- decode */

/* beta-multiplication in the FORWARD direction. The ladder computes
 * y[m] = bbar^m x with
 *     y0 = -(p0+p1), y1 = p0-p1, y2 = -(p2+p3), y3 = p2-p3,
 * i.e. y = Bbar p. Since <a, Bbar x> = <Bbar^T a, x>, multiplying a
 * codeword component by beta is Bbar^T — that is this map. It is what
 * turns the ladder form into an explicit weight vector. */
static void beta_fwd(int32_t p[4])
{
    int32_t q0 = -p[0] + p[1];
    int32_t q1 = -p[0] - p[1];
    int32_t q2 = -p[2] + p[3];
    int32_t q3 = -p[2] - p[3];
    p[0] = q0; p[1] = q1; p[2] = q2; p[3] = q3;
}

/* Sign patterns of the 16 half-integer units (table indices 8..23),
 * lexicographic sign order (++++)..(----) — Appendix A, mirroring
 * HALF_NEG in fcs_kernel.c. Kept as a separate copy on purpose: if the
 * two ever disagree, fc_gemv_test fails loudly instead of both drifting
 * together. */
static const int8_t HALF_NEG[16][4] = {
    {0,0,0,0},{0,0,0,1},{0,0,1,0},{0,0,1,1},
    {0,1,0,0},{0,1,0,1},{0,1,1,0},{0,1,1,1},
    {1,0,0,0},{1,0,0,1},{1,0,1,0},{1,0,1,1},
    {1,1,0,0},{1,1,0,1},{1,1,1,0},{1,1,1,1},
};

/* 2u for canonical unit index u: axis units are +-2 e_j, half units are
 * (+-1,+-1,+-1,+-1). Matches unit_dot2 term by term. */
static void unit2(unsigned u, int32_t v[4])
{
    v[0] = v[1] = v[2] = v[3] = 0;
    if (u < 8) {
        v[u >> 1] = (u & 1) ? -2 : 2;
        return;
    }
    const int8_t *n = HALF_NEG[u - 8];
    for (int i = 0; i < 4; i++) v[i] = n[i] ? -1 : 1;
}

/* 2d for digit code 0..3, matching digit_dot2. */
static void digit2(unsigned code, int32_t v[4])
{
    switch (code) {
    case 0:  v[0] = 0; v[1] = 0; v[2] = 0; v[3] = 0;  break;
    case 1:  v[0] = 2; v[1] = 0; v[2] = 0; v[3] = 0;  break;
    case 2:  v[0] = 1; v[1] = 1; v[2] = 1; v[3] = 1;  break;
    default: v[0] = 1; v[1] = 1; v[2] = 1; v[3] = -1; break;
    }
}

void fc_decode_w(const fcs_sym *s, int32_t w[4])
{
    w[0] = w[1] = w[2] = w[3] = 0;
    if (s->zero) return;

    int32_t term[4];
    unit2(s->u, term);
    for (unsigned m = 0; m < (unsigned)(s->t + s->T); m++) beta_fwd(term);
    for (int i = 0; i < 4; i++) w[i] += term[i];

    for (unsigned k = 0; k < s->T; k++) {
        digit2(s->d[k], term);
        for (unsigned m = 0; m < (unsigned)(s->t + k); m++) beta_fwd(term);
        for (int i = 0; i < 4; i++) w[i] += term[i];
    }
    for (int i = 0; i < 4; i++) w[i] <<= s->o;
}

/* --------------------------------------------------------------- helpers */

int32_t fc_absmax(const int32_t *x, size_t n)
{
    int32_t m = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t a = x[i] < 0 ? -x[i] : x[i];
        if (a > m) m = a;
    }
    return m;
}

/* ------------------------------------------------------------- reference */

static size_t ref_scratch(uint32_t n_rows, uint32_t n_chunks)
{
    (void)n_rows;
    return (size_t)n_chunks * FCS_LADDER_LEVELS * 4 * sizeof(int32_t);
}

void fc_gemv_ref_raw(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1,
                     const int32_t *x, int64_t *acc, void *state,
                     void *scratch)
{
    (void)state; (void)n_rows;
    int32_t (*lad)[FCS_LADDER_LEVELS][4] = scratch;

    for (uint32_t c = 0; c < n_chunks; c++)
        fcs_ladder(x + 4 * (size_t)c, lad[c], FCS_LADDER_LEVELS);

    for (uint32_t r = r0; r < r1; r++) {
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        int64_t a = 0;
        for (uint32_t c = 0; c < n_chunks; c++)
            a += fcs_chunk_dot2(&row[c], lad[c]);
        acc[r] = a;
    }
}

const fc_kernel fc_kernel_ref = {
    .name            = "ref",
    .isa             = "portable",
    .family          = "ladder-select-add",
    .note            = "normative scalar reference: fcs_ladder + "
                       "fcs_chunk_dot2 verbatim, int64 accumulators",
    .multiplier_free = 1, .residency = FC_RES_LADDER,
    .rank            = 0,
    .available       = NULL,
    .prepare         = NULL,
    .release         = NULL,
    .scratch_bytes   = ref_scratch,
    .gemv            = fc_gemv_ref_raw,
};

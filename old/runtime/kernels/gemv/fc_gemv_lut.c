/* fc_gemv_lut.c — multiplier-free datapath, table form. Portable C.
 *
 * Same family as `ref` (select, add, subtract, shift, compare — no
 * multiplier anywhere), but it hoists the per-symbol arithmetic out of
 * the row loop. The observation: for one activation chunk there are only
 * 6 ladder levels x 24 units = 144 possible unit terms and 6 x 4 = 24
 * possible digit terms, and EVERY row reuses them. `ref` recomputes them
 * once per (row, chunk); this builds them once per chunk and the row loop
 * becomes load-add-shift.
 *
 *   ref  per symbol at T=2: ~9 adds + 1 shift
 *   lut  per symbol at T=2:  3 loads + 3 adds + 1 shift
 *
 * The tables are built from the ladder by adds and negations only, so the
 * multiplier-free claim is unaffected. Values are identical to `ref` term
 * by term — this is a reassociation of the same integer sum, not an
 * approximation, and int32 range is guaranteed by the |x| < 2^15 gate
 * below (see DESIGN.md sec 4). Above that gate it defers to `ref` rather
 * than narrowing silently.
 *
 * Chunks are processed in tiles so the tables stay resident: a full-width
 * table for a 4096-column matrix would be ~690 KB and the row loop would
 * stream all of it per row. One tile is FC_LUT_TILE x 672 bytes.
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv.h"

#define FC_LUT_TILE 32          /* chunks per tile: 32 * 672 B = 21 KB */
#define FC_LUT_UNITS 24
#define FC_LUT_STRIDE (FCS_LADDER_LEVELS * (FC_LUT_UNITS + 4))

/* Per tile-chunk table: [level][0..23] unit terms then [level][24..27]
 * digit terms, flattened. Layout keeps one level's 28 entries contiguous
 * because a symbol reads its unit and its digits from adjacent levels. */
#define TBL_U(base, m, u) ((base)[(m) * (FC_LUT_UNITS + 4) + (u)])
#define TBL_D(base, m, c) ((base)[(m) * (FC_LUT_UNITS + 4) + FC_LUT_UNITS + (c)])

static size_t lut_scratch(uint32_t n_rows, uint32_t n_chunks)
{
    (void)n_rows;
    /* Whichever is larger: the tile tables, or the full-width ladder the
     * out-of-gate fallback below builds. Sizing for the tables alone
     * would overflow the fallback past ~224 chunks. */
    size_t tables = (size_t)FC_LUT_TILE * FC_LUT_STRIDE * sizeof(int32_t);
    size_t ladder = (size_t)n_chunks * FCS_LADDER_LEVELS * 4 * sizeof(int32_t);
    return tables > ladder ? tables : ladder;
}

/* Build the 28 terms per level for one chunk. All adds/negations. */
static void build_chunk_table(const int32_t x[4], int32_t *tbl)
{
    int32_t y[FCS_LADDER_LEVELS][4];
    fcs_ladder(x, y, FCS_LADDER_LEVELS);

    for (int m = 0; m < FCS_LADDER_LEVELS; m++) {
        const int32_t a = y[m][0], b = y[m][1], c = y[m][2], d = y[m][3];

        /* axis units 0..7: 2*<+-e_j, y> = +-2*y_j */
        for (int j = 0; j < 4; j++) {
            int32_t v = y[m][j] << 1;
            TBL_U(tbl, m, 2 * j)     =  v;
            TBL_U(tbl, m, 2 * j + 1) = -v;
        }

        /* half units 8..23: 2*<u,y> = sum_i s_i y_i, s in {+1,-1}^4, in
         * the lexicographic sign order of Appendix A's HALF_NEG. Built as
         * a two-level butterfly: 4 + 4 partials, then 16 sums. Sign bit 3
         * of the pattern index is component 0. */
        const int32_t Q[4] = { a + b, a - b, -a + b, -a - b };
        const int32_t P[4] = { c + d, c - d, -c + d, -c - d };
        for (int p = 0; p < 16; p++)
            TBL_U(tbl, m, 8 + p) = Q[(p >> 2) & 3] + P[p & 3];

        /* digit codes 0..3, matching digit_dot2 */
        TBL_D(tbl, m, 0) = 0;
        TBL_D(tbl, m, 1) = a << 1;
        TBL_D(tbl, m, 2) = a + b + c + d;
        TBL_D(tbl, m, 3) = a + b + c - d;
    }
}

static void lut_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1,
                     const int32_t *x, int64_t *acc, void *state,
                     void *scratch)
{
    (void)state; (void)n_rows;

    /* Range gate: table entries are int32. Growth above |x| is 2^5 across
     * the ladder, x4 for a half unit's four-term sum, and the octave
     * shift is applied after the load in int64 — so |x| < 2^15 keeps
     * every table entry inside int32 with room to spare. Outside the
     * gate, hand the whole call to the int64 reference. */
    if (fc_absmax(x, (size_t)n_chunks * 4) >= FC_X_SAFE_MAX) {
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
        return;
    }

    int32_t *tbl = scratch;
    /* Zero only THIS range. Clearing all n_rows would erase rows another
     * thread had already written — the accumulate-over-tiles structure is
     * what makes this kernel, alone among the four, able to trample
     * outside its range. */
    memset(acc + r0, 0, (size_t)(r1 - r0) * sizeof *acc);

    for (uint32_t c0 = 0; c0 < n_chunks; c0 += FC_LUT_TILE) {
        uint32_t cn = n_chunks - c0;
        if (cn > FC_LUT_TILE) cn = FC_LUT_TILE;

        for (uint32_t j = 0; j < cn; j++)
            build_chunk_table(x + 4 * (size_t)(c0 + j),
                              tbl + (size_t)j * FC_LUT_STRIDE);

        for (uint32_t r = r0; r < r1; r++) {
            const fcs_sym *row = syms + (size_t)r * n_chunks + c0;
            int64_t a = acc[r];
            for (uint32_t j = 0; j < cn; j++) {
                const fcs_sym *s = &row[j];
                if (s->zero) continue;
                const int32_t *t = tbl + (size_t)j * FC_LUT_STRIDE;
                int32_t v = TBL_U(t, s->t + s->T, s->u);
                for (unsigned k = 0; k < s->T; k++)
                    v += TBL_D(t, s->t + k, s->d[k]);
                a += (int64_t)v << s->o;
            }
            acc[r] = a;
        }
    }
}

const fc_kernel fc_kernel_lut = {
    .name            = "lut",
    .isa             = "portable",
    .family          = "ladder-select-add",
    .note            = "per-chunk ladder term tables (6 levels x 24 units "
                       "+ 4 digit codes), tiled; row loop is load-add-shift",
    .multiplier_free = 1, .residency = FC_RES_LADDER,
    .rank            = 10,
    .available       = NULL,
    .prepare         = NULL,
    .release         = NULL,
    .scratch_bytes   = lut_scratch,
    .gemv            = lut_gemv,
};

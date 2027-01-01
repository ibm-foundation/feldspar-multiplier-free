/* fcs_kernel.c — the positional datapath: select, add, subtract, shift only. */
#include "fcs_kernel.h"

void fcs_ladder(const int32_t x[4], int32_t y[][4], int levels)
{
    y[0][0] = x[0]; y[0][1] = x[1]; y[0][2] = x[2]; y[0][3] = x[3];
    for (int m = 1; m < levels; m++) {
        const int32_t *p = y[m - 1];
        y[m][0] = -(p[0] + p[1]);
        y[m][1] =   p[0] - p[1];
        y[m][2] = -(p[2] + p[3]);
        y[m][3] =   p[2] - p[3];
    }
}

/* Sign patterns of the 16 half-integer units (table indices 8..23),
 * lexicographic sign order (++++) .. (----), Appendix A. */
static const int8_t HALF_NEG[16][4] = {
    {0,0,0,0},{0,0,0,1},{0,0,1,0},{0,0,1,1},
    {0,1,0,0},{0,1,0,1},{0,1,1,0},{0,1,1,1},
    {1,0,0,0},{1,0,0,1},{1,0,1,0},{1,0,1,1},
    {1,1,0,0},{1,1,0,1},{1,1,1,0},{1,1,1,1},
};

/* 2*<u, y> for a canonical unit. Axis units (idx 0..7): one select, one
 * shift, one negate. Half units: three adds/subs. */
static int64_t unit_dot2(unsigned u, const int32_t y[4])
{
    if (u < 8) {
        int64_t v = (int64_t)y[u >> 1] << 1;
        return (u & 1) ? -v : v;
    }
    const int8_t *n = HALF_NEG[u - 8];
    int64_t acc = n[0] ? -(int64_t)y[0] : (int64_t)y[0];
    acc += n[1] ? -(int64_t)y[1] : (int64_t)y[1];
    acc += n[2] ? -(int64_t)y[2] : (int64_t)y[2];
    acc += n[3] ? -(int64_t)y[3] : (int64_t)y[3];
    return acc;
}

/* 2*<d_code, y>: code 00 nothing, 01 one select+shift, 10/11 three
 * adds/subs (spec §2 digit inner-product costs). */
static int64_t digit_dot2(unsigned code, const int32_t y[4])
{
    switch (code) {
    case 0:  return 0;
    case 1:  return (int64_t)y[0] << 1;
    case 2:  return (int64_t)y[0] + y[1] + y[2] + y[3];
    default: return (int64_t)y[0] + y[1] + y[2] - y[3];
    }
}

int64_t fcs_chunk_dot2(const fcs_sym *s, const int32_t y[][4])
{
    if (s->zero)
        return 0;
    int64_t acc = unit_dot2(s->u, y[s->t + s->T]);
    for (unsigned k = 0; k < s->T; k++)
        acc += digit_dot2(s->d[k], y[s->t + k]);
    return acc << s->o;
}

/* --- ternary tensor-class profile ------------------------------------ */

static int8_t TRIT5[243][5];
static int trit5_ready;

const int8_t (*fcs_trit_table(void))[5]
{
    if (!trit5_ready) {          /* idempotent: concurrent first calls write
                                    identical values */
        for (int b = 0; b < 243; b++) {
            int v = b;
            for (int i = 0; i < 5; i++) { TRIT5[b][i] = (int8_t)(v % 3 - 1); v /= 3; }
        }
        trit5_ready = 1;
    }
    return (const int8_t (*)[5])TRIT5;
}

int64_t fcs_trit_row_dot2(const uint8_t *plane1, const uint8_t *plane2,
                          uint32_t n_w, const int32_t *x)
{
    const int8_t (*T)[5] = fcs_trit_table();
    int64_t a1 = 0, a2 = 0;
    for (uint32_t i = 0; i < n_w; i++) {
        int t = T[plane1[i / 5]][i % 5];
        if (t > 0) a1 += x[i]; else if (t < 0) a1 -= x[i];
        if (plane2) {
            t = T[plane2[i / 5]][i % 5];
            if (t > 0) a2 += x[i]; else if (t < 0) a2 -= x[i];
        }
    }
    return (a1 << 1) + a2;
}

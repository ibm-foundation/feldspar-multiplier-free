// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Self-Contained Reference Implementation for `tb_coded_cosim.cpp`
//
// Exact bit-for-bit C99 mirror of `feldspar-refresh` (`reference.c` + `emit.c`)
// and `crates/twindragon-core/src/coded_act.rs` + `symbol.rs`:
//   - Hurwitz base beta = -(1 + i), conj(beta) = (-1 + i)
//   - 24 units in emit.c / reference.c indexing:
//       u < 8:  axis j = u >> 1, sign = (u & 1) ? -2 : +2
//       u >= 8: half-integer p = u - 8, bit (3-j) = sign of coord j (1 => -1)
//   - Tail digits d in {0, 1, 2, 3}: 0, (2,0,0,0), (1,1,1,1), (1,1,1,-1)
//   - `fld_numeral_vector`, `fld_ladder`, `fld_symbol_dot2`, `fld_emit_nearest`
// =============================================================================
#ifndef FELDSPAR_H
#define FELDSPAR_H

#include <stdint.h>

#define FLD_LEVELS 8

typedef struct {
    uint8_t zero;
    uint8_t twist;
    uint8_t unit;
    uint8_t octave;
    uint8_t tail_len;
    uint8_t digit[4];
} fld_symbol;

typedef struct {
    uint8_t zero;
    uint8_t twist;
    uint8_t unit;
    uint8_t octave;
} fld_numeral;

static inline void fld_unit_vec2(uint8_t u, int32_t v[4]) {
    v[0] = 0; v[1] = 0; v[2] = 0; v[3] = 0;
    if (u < 8) {
        v[u >> 1] = (u & 1) ? -2 : 2;
    } else {
        uint8_t p = (uint8_t)(u - 8);
        v[0] = (p & 8) ? -1 : 1;
        v[1] = (p & 4) ? -1 : 1;
        v[2] = (p & 2) ? -1 : 1;
        v[3] = (p & 1) ? -1 : 1;
    }
}

// Left multiplication by beta = -(1 + i):
// -(1 + i) * (a + bi + cj + dk) = (-(a - b), -(a + b), -(c - d), -(c + d))
static inline void fld_mul_beta(const int32_t in[4], int32_t out[4]) {
    int32_t a = in[0], b = in[1], c = in[2], d = in[3];
    out[0] = -(a - b);
    out[1] = -(a + b);
    out[2] = -(c - d);
    out[3] = -(c + d);
}

// Left multiplication by conj(beta) = (-1 + i):
// (-1 + i) * (a + bi + cj + dk) = (-(a + b), a - b, -(c + d), c - d)
static inline void fld_mul_conj_beta_i32(const int32_t in[4], int32_t out[4]) {
    int32_t a = in[0], b = in[1], c = in[2], d = in[3];
    out[0] = -(a + b);
    out[1] =  (a - b);
    out[2] = -(c + d);
    out[3] =  (c - d);
}

static inline void fld_numeral_vector(const fld_numeral *a, int32_t X[4]) {
    if (a->zero) {
        X[0] = X[1] = X[2] = X[3] = 0;
        return;
    }
    int32_t v[4];
    fld_unit_vec2(a->unit, v);
    if (a->twist) {
        int32_t bv[4];
        fld_mul_beta(v, bv);
        for (int k = 0; k < 4; k++) v[k] = bv[k];
    }
    for (int k = 0; k < 4; k++) {
        X[k] = v[k] << a->octave;
    }
}

static inline void fld_ladder(const int32_t X[4], int32_t y[FLD_LEVELS][4]) {
    for (int k = 0; k < 4; k++) y[0][k] = X[k];
    for (int lvl = 1; lvl < FLD_LEVELS; lvl++) {
        fld_mul_conj_beta_i32(y[lvl - 1], y[lvl]);
    }
}

static inline int64_t fld_dot_unit(uint8_t u, const int32_t y[4]) {
    int32_t v[4];
    fld_unit_vec2(u, v);
    return (int64_t)v[0] * (int64_t)y[0] +
           (int64_t)v[1] * (int64_t)y[1] +
           (int64_t)v[2] * (int64_t)y[2] +
           (int64_t)v[3] * (int64_t)y[3];
}

// Exact doubled inner product matching `twindragon_coded_rom_t0` / `t2`:
// For symbol V = 2^o * (u * beta^(t + T) + sum_{k=0}^{T-1} digit[k] * beta^(t + k)):
//   <2*V, X> = 2^o * ( <2*u, y[t + T]> + sum_{k=0}^{T-1} <2*digit[k], y[t + k]> )
// Using adjoint identity <beta * w, x> == <w, conj(beta) * x>.
static inline int64_t fld_symbol_dot2(const fld_symbol *s, const int32_t y[FLD_LEVELS][4]) {
    static const uint8_t DIGIT_UNIT[4] = { 0, 0, 8, 9 }; // 0=none, 1=+1 (u=0), 2=(1,1,1,1) (u=8), 3=(1,1,1,-1) (u=9)
    if (s->zero) return 0;
    int64_t acc = fld_dot_unit(s->unit, y[s->twist + s->tail_len]);
    for (unsigned k = 0; k < s->tail_len; k++) {
        uint8_t d = s->digit[k];
        if (d != 0) {
            acc += fld_dot_unit(DIGIT_UNIT[d], y[s->twist + k]);
        }
    }
    return acc << s->octave;
}

static inline void fld_best_of_level(const int64_t y[4], int64_t *p_out, uint8_t *u_out) {
    int64_t axis = 0;
    int64_t half = 0;
    uint8_t au = 0;
    uint8_t hp = 0;
    for (int j = 0; j < 4; j++) {
        int64_t m = (y[j] < 0) ? -y[j] : y[j];
        half += m;
        if (y[j] < 0) hp |= (uint8_t)(8u >> j);
        int64_t m2 = m + m;
        if (m2 > axis) {
            axis = m2;
            au = (uint8_t)((j << 1) | (y[j] < 0 ? 1 : 0));
        }
    }
    if (axis >= half) {
        *p_out = axis;
        *u_out = au;
    } else {
        *p_out = half;
        *u_out = (uint8_t)(8u + hp);
    }
}

static inline unsigned fld_octave_for(uint64_t p, uint64_t c3) {
    if (p <= c3) return 0;
    unsigned e = (unsigned)(__builtin_clzll(c3) - __builtin_clzll(p));
    if ((c3 << e) < p) e++;
    return e;
}

static inline int fld_emit_nearest(const int64_t R[4], fld_numeral *a, unsigned *e_out, int64_t atom[4]) {
    int64_t y1[4] = {
        -(R[0] + R[1]),
          R[0] - R[1],
        -(R[2] + R[3]),
          R[2] - R[3]
    };
    int found = 0;
    __int128 best_gain = 0;
    unsigned best_e = 0;
    uint8_t best_t = 0;
    uint8_t best_u = 0;

    for (uint8_t t = 0; t < 2; t++) {
        int64_t p = 0;
        uint8_t u = 0;
        fld_best_of_level(t ? y1 : R, &p, &u);
        if (p <= 0) continue;
        uint64_t c = t ? 4ULL : 2ULL;
        unsigned e = fld_octave_for((uint64_t)p, 3ULL * c);
        __int128 gain = ((__int128)p - ((__int128)c << e)) << (e + 1);
        if (gain <= 0) continue;
        if (!found || gain > best_gain || (gain == best_gain && e < best_e)) {
            found = 1;
            best_gain = gain;
            best_e = e;
            best_t = t;
            best_u = u;
        }
    }

    if (!found) {
        if (a) { a->zero = 1; a->twist = 0; a->unit = 0; a->octave = 0; }
        if (e_out) *e_out = 0;
        if (atom) { atom[0] = atom[1] = atom[2] = atom[3] = 0; }
        return 0;
    }

    int32_t d[4];
    fld_unit_vec2(best_u, d);
    if (best_t) {
        int32_t bd[4];
        fld_mul_beta(d, bd);
        for (int k = 0; k < 4; k++) d[k] = bd[k];
    }
    if (a) {
        a->zero = 0;
        a->twist = best_t;
        a->unit = best_u;
        a->octave = 0;
    }
    if (e_out) *e_out = best_e;
    if (atom) {
        for (int k = 0; k < 4; k++) atom[k] = ((int64_t)d[k]) << best_e;
    }
    return 1;
}

#endif // FELDSPAR_H

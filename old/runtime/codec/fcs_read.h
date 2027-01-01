/* fcs_read.h — C-side reader for the .fs3 reference stream (v4.4
 * container; layout defined by reference/v3/fspec3/stream.py, which is
 * the source of truth — this reader is cross-verified bit-exact against
 * Python-written streams in fcs_selftest).
 *
 * The header's mandatory attention-treatment record (registry X1) is
 * parsed and surfaced, never skipped: a caller that ignores it cannot
 * claim conformance.
 */
#ifndef FCS_READ_H
#define FCS_READ_H

#include <stddef.h>
#include <stdint.h>

#include "fcs_kernel.h"

/* Rate classes in serialization-id order (stream.py CLASS_IDS).
 * ids 10, 11 = the ternary tensor-class profile (fspec3/ternary.py;
 * docs/feldspar-ternary-profile-design-v0_1.md): family "ternary",
 * depth = number of trit planes; twist/T/glue do not apply (0). */
typedef struct {
    const char *name;
    uint8_t twist_free, T, glue;
    uint8_t ternary, depth;
} fcs_class;
#define FCS_N_CLASSES 12
#define FCS_FIRST_TERNARY_CLASS 10
#define FCS_TRIT_MAX_DEPTH 2      /* the doubled-integer datapath convention
                                     (acc2 = sum x (2 t1 + t2)) is exact only
                                     to depth 2; deeper classes are not listed */
static const fcs_class FCS_CLASSES[FCS_N_CLASSES] = {
    {"C0-", 0, 0, 0, 0, 0}, {"C0", 1, 0, 0, 0, 0}, {"C1g", 1, 1, 1, 0, 0},
    {"C1", 1, 1, 0, 0, 0},  {"C2g", 1, 2, 1, 0, 0}, {"C2", 1, 2, 0, 0, 0},
    {"C3g", 1, 3, 1, 0, 0}, {"C3", 1, 3, 0, 0, 0},  {"C4g", 1, 4, 1, 0, 0},
    {"C4", 1, 4, 0, 0, 0},
    {"T1", 0, 0, 0, 1, 1},  {"T2", 0, 0, 0, 1, 2},
};

/* Ternary planes as read: five trits per byte (byte = sum (t_i+1) 3^i,
 * <= 242), plane-major, each row's run padded to a byte. Row r's bytes in
 * plane k (0-based) start at plane[k] + ord[k][r] * row_bytes, or are
 * absent (ord[k][r] == FCS_TRIT_ABSENT) when the row's depth is <= k. */
#define FCS_TRIT_ABSENT UINT32_MAX
#define FCS_TRITS_PER_BYTE 5

typedef struct {
    uint8_t class_id;          /* index into FCS_CLASSES */
    uint8_t menu_id;
    uint8_t attn_qk, attn_av, attn_kv, attn_mf;   /* X1 record codes */
    char attn_note[256];
    uint32_t n_rows, n_chunks;
    int8_t *e;                 /* [n_rows] row scale exponents */
    uint8_t *row_class;        /* [n_rows] per-row class ids (R4; equals
                                  class_id everywhere on minor-0 streams) */
    fcs_sym *syms;             /* [n_rows * n_chunks]; NULL on a ternary
                                  stream */
    /* --- ternary tensor-class profile (class_id >= FCS_FIRST_TERNARY_CLASS);
     * all zero/NULL on a Hurwitz stream. Trailing fields: the Rust FFI
     * mirror (runtime/lm-rs/src/ffi.rs Fs3Stream) MUST match, and any
     * future growth of this struct MUST stay trailing — the C reader
     * writes into a struct the Rust side allocates, so a non-trailing
     * change is a silent memory-corruption hazard for any consumer built
     * against the older layout. If one is ever unavoidable, flag it
     * loudly in the commit subject (agreed with the lm-rs/profile owner,
     * 2026-08-23). */
    uint8_t   ternary;                          /* 1 = ternary stream */
    uint8_t   trit_dmax;                        /* max depth over rows */
    uint32_t  trit_row_bytes;                   /* ceil(4 n_chunks / 5) */
    uint8_t  *trit_depth;                       /* [n_rows] per-row depth */
    uint8_t  *trit_plane[FCS_TRIT_MAX_DEPTH];   /* owned packed planes */
    uint32_t *trit_ord[FCS_TRIT_MAX_DEPTH];     /* [n_rows] ordinal|ABSENT */
} fcs_stream;

/* Row r's packed trit run in plane k (0-based), or NULL if absent. */
static inline const uint8_t *fcs_trit_row(const fcs_stream *s, uint32_t r,
                                          unsigned k)
{
    if (!s->ternary || k >= s->trit_dmax || s->trit_ord[k][r] == FCS_TRIT_ABSENT)
        return NULL;
    return s->trit_plane[k] + (size_t)s->trit_ord[k][r] * s->trit_row_bytes;
}

/* Parse a serialized stream. Returns 0 on success; nonzero with a
 * message in err otherwise. On success caller owns out->e/out->syms
 * (release with fcs_stream_free). */
int fcs_read_stream(const uint8_t *data, size_t len, fcs_stream *out,
                    char *err, size_t errlen);
void fcs_stream_free(fcs_stream *s);


/* TEMP compat alias for in-flight branches (snug's dqx kernel
 * signatures predate the fs3->fcs rename, 2026-08-28); remove after
 * their merge. */
#define fs3_sym fcs_sym

#endif /* FCS_READ_H */

/* fc_gemv_int.h — internal interface shared between the dequant kernels.
 * Not part of the engine-facing API; kernels only.
 */
#ifndef FC_GEMV_INT_H
#define FC_GEMV_INT_H

#include "fc_gemv.h"

/* Decoded weight cache: w16[r * row_stride + 4*c + i] = the exact integer
 * 4-vector of symbol (r, c). row_stride = 4 * n_chunks, padded up so each
 * row starts 64-byte aligned for the vector kernels. */
typedef struct {
    int16_t *w16;
    size_t   row_stride;      /* in int16 elements */
    uint32_t n_rows, n_chunks;
} fc_dq_state;

int    fc_dq_prepare(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     void **state, size_t *bytes);
void   fc_dq_release(void *state);
size_t fc_dq_scratch(uint32_t n_rows, uint32_t n_chunks);
size_t fc_dq_prepare_bytes(uint32_t n_rows, uint32_t n_chunks);

/* Shared prologue for every dequant kernel: verifies the int16 range gate
 * and narrows x into scratch. Returns the int16 activation vector, or
 * NULL if the call must be handed to the int64 reference. */
int16_t *fc_dq_prologue(uint32_t n_chunks, const int32_t *x, void *scratch);

/* Wide (4-limb) rows over the dq cache — shared by the dq family and
 * registered as gemv_wide_rows on each of its kernels. */
int fc_dq_wide_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1,
                    const int32_t *x4, int64_t *acc4);

/* N-plane int16 wide rows over the dq cache (SIMD multiply-accumulate
 * where the ISA has it, exact portable loop otherwise). */
int fc_dq_wide16_rows(void *state, uint32_t n_rows, uint32_t n_chunks,
                      uint32_t r0, uint32_t r1,
                      const int16_t *xp, uint32_t nplanes, int64_t *acc);

/* The int64 reference, for out-of-gate fallback inside a dequant kernel. */
void fc_dq_fallback(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                    void *scratch);

/* --- ternary tensor-class profile (FC_CODE_TRIT) ------------------------
 * Unpacked-plane state shared by the select-add kernels: one int8 trit per
 * weight per plane, t[(r * dmax + k) * stride + i], rows padded to a
 * 64-byte stride; absent planes (depth-1 rows in a depth-2 matrix) are all
 * zero so the inner loop is uniform. Built by fc_gemv_trit.c (hosted);
 * consumed by fc_gemv_trit_simd.c (freestanding). */
typedef struct {
    int8_t  *t;
    size_t   stride;
    uint32_t n_rows, n_w;
    uint8_t  dmax;
} fc_trit_state;

size_t fc_trit_prepare_bytes(const fc_trit_mat *m);
int    fc_trit_prepare(const fc_trit_mat *m, void **state, size_t *bytes);
void   fc_trit_release(void *state);
size_t fc_trit_scratch(const fc_trit_mat *m);

/* Columns per int32 partial before draining to int64 (gate argument in
 * fc_gemv_trit_simd.c). */
#define FC_TRIT_BLOCK 4096u
/* --- pk packed weight form (fc_gemv_pkpack.c), shared CPU/CUDA -------- */

typedef struct {
    uint8_t  *pk;            /* bit-packed ids, rows 4-byte aligned      */
    size_t    pk_bytes;
    uint32_t *rowoff;        /* per-row byte offset into pk              */
    uint16_t *rowmeta;       /* per-row width | profile<<8               */
    int16_t  *tables;        /* all 10 profile tables, 4 int16 per id    */
    size_t    tab_elems;     /* total ids across tables                  */
    uint32_t  tab_off[10];   /* per-profile id offset into tables        */
} fc_pk_pack_t;

uint32_t fc_pk_block(uint32_t twists, unsigned T);
uint32_t fc_pk_off(uint32_t twists, unsigned T);
uint32_t fc_pk_count(int profile);
uint32_t fc_pk_width(int profile);
uint32_t fc_pk_local_id(const fcs_sym *s, uint32_t twists);
size_t   fc_pk_tables_total(void);
int      fc_pk_pack(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    fc_pk_pack_t *out);
void     fc_pk_pack_free(fc_pk_pack_t *out);

#endif /* FC_GEMV_INT_H */

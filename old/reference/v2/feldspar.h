/* feldspar.h — C implementation of the Feldspar exact Boolean execution model.
 * Portable C11; the bit-sliced kernel uses only uint64_t {xor,and,or,not,shift,
 * popcount} plane operations, which is the design's execution model verbatim.
 * Runs identically on little-endian (x86-64, ppc64le, aarch64) and big-endian
 * (s390x) targets: planes are built by explicit shifts, never type-punned.
 * feldspar-experimental; no production-repo contact. */
#ifndef FELDSPAR_H
#define FELDSPAR_H
#include <stdint.h>
#include <stddef.h>

/* label code: o<<5 | s<<4 | p<<2 | t  (48 valid of 64) */

typedef struct {                 /* activation tensor, chunk-major */
    int nc;                      /* number of 4-coordinate chunks   */
    int nw;                      /* ceil(nc/64) plane words         */
    uint8_t *vlab;               /* conjugated angle label per chunk */
    uint8_t *texp;               /* dyadic exponent, window [0,7]    */
    int32_t (*rho)[4];            /* residual, doubled coords; (2,0,0,0) = skeleton */
    /* packed planes (built once per token, shared across all rows) */
    uint64_t *pl[6];             /* label planes: o,s,p1,p0,t1,t0    */
    uint64_t *tp[3];             /* exponent bit-planes              */
    uint64_t *valid;             /* lane-valid mask (tail)           */
    uint64_t *occ;               /* residual-occupied mask           */
    int nocc; int32_t *occ_idx;  /* occupied lane list               */
    int64_t ebase;               /* per-tensor exponent base (quarter-unit ledger) */
} fs_acts;

typedef struct {                 /* one weight matrix, rows x (in/4) chunks */
    int rows, nc, nw;
    uint8_t *wlab;               /* rows*nc labels                   */
    uint8_t *kw;                 /* per-row exponent                 */
    uint64_t *wpl;               /* prepacked planes: rows*6*nw      */
} fs_mat;

void     fs_selftest(void);                       /* circuit vs tables + golden */
void     fs_acts_alloc(fs_acts *a, int nc);
void     fs_acts_pack(fs_acts *a);                /* build planes from arrays   */
void     fs_mat_init(fs_mat *m, int rows, int in_dim, uint64_t *seed);
int64_t  fs_row_scalar(const fs_acts *a, const uint8_t *wlab, int kw);
int64_t  fs_row_bitsliced(const fs_acts *a, const fs_mat *m, int r);
void     fs_gemv_bitsliced(const fs_acts *a, const fs_mat *m, int64_t *y);
void     fs_gemv_scalar(const fs_acts *a, const fs_mat *m, int64_t *y);
/* write side: quarter-unit outputs -> next-layer activation tensor (b=0 or
 * carry residuals). Returns fraction of chunks clamped by the exponent window. */
double   fs_writeside(const int64_t *y, int n, int64_t ebase_in, fs_acts *out, int keep_rho);
uint64_t fs_rng(uint64_t *s);
#endif

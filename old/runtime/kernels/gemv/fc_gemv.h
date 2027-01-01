/* fc_gemv.h — portable multi-ISA coded-GEMV kernel layer.
 *
 * SPEC OF RECORD: spec/feldspar-codec-spec-v4.4.tex (codec major 4).
 * Design spec for this layer: runtime/kernels/gemv/DESIGN.md.
 *
 * NAMING: this layer is `fc_`, not `fcs_`, and that is the general rule
 * now — a name carries a version ONLY when it names a frozen line kept
 * for the record (reference/v2, engines/archive). See
 * runtime/codec/DESIGN.md sec 5. `fcs_` names the coded-stream code; `.fs3` remains the artifact extension only (rename 2026-08-28) — kept where they
 * name the STREAM FORMAT, which survived the 3->4 codec bump because
 * renaming a format orphans every artifact already written under it.
 * The CONTAINER is `fsc` (2026-08-17; was `fs3c`, which baked a spec
 * major into a name that is not a stream format).
 *
 * One operation, several datapaths. Every kernel registered here computes
 * the SAME exact integer:
 *
 *     acc[r] = sum_c  2 * < 2^{o_rc} V(t,u,d)_rc , x_c >          (exact)
 *
 * for a coded matrix of n_rows x n_chunks symbols against an integer
 * activation vector x[4*n_chunks]. The row-exponent epilogue (>>1, <<e_r)
 * belongs to the caller, exactly as in fcs_kernel.h.
 *
 * WHY A KERNEL CHOICE EXISTS AT ALL (spec v4.4 sec 1, CLAUDE.md rule 4):
 * exactness is the conformance condition; multiplier-free is a property
 * the codec ENABLES and an engine CLAIMS. So a dequantize-and-multiply
 * datapath is fully conformant provided it is bit-exact — it forfeits the
 * multiplier_free claim, never correctness. This layer makes that a
 * runtime flag instead of a fork: `--kernel` / FC_KERNEL picks the
 * datapath, and the engine's fc_conformance record is assembled FROM the
 * selected kernel, so the declaration can never drift from what ran.
 *
 * THE BIT-EXACTNESS CONTRACT is the whole point: fc_gemv_test asserts
 * every registered kernel returns int64-identical accumulators to the
 * `ref` kernel over exhaustive symbol enumeration and randomised streams.
 * A kernel that cannot meet it does not get registered.
 *
 * Kernel families (fc_kernel.family):
 *   "ladder-select-add"    select, add, subtract, shift, compare only.
 *                          multiplier_free = 1.
 *   "dequant-and-multiply" symbol decoded to its explicit integer
 *                          4-vector, then integer multiply-accumulate.
 *                          Bit-exact => conformant; multiplier_free = 0.
 *   "bitslice"             bit-plane decomposition (not in this layer yet).
 *
 * The identity that makes the second family exact rather than approximate:
 * the ladder form <V,x> = <u, bbar^{t+T} x> + sum_k <d_k, bbar^{t+k} x> is
 * the adjoint of V = beta^{t+T} u + sum_k beta^{t+k} d_k. So V has an
 * explicit 4-vector of half-integers; w = 2 * 2^o * V is an integer
 * 4-vector of small magnitude, and sum_i w_i x_i is the same integer the
 * ladder produces. Dequantisation here is EXACT, not a rounding — nothing
 * is snapped, so CLAUDE.md rule 2 is not in play.
 */
#ifndef FC_GEMV_H
#define FC_GEMV_H

#include <stddef.h>
#include <stdint.h>

/* The symbol type and ladder constants stay with the format reader; the
 * stream struct is needed to borrow a ternary stream's planes. */
#include "../../codec/fcs_kernel.h"
#include "../../codec/fcs_read.h"

/* Activation magnitude bound under which the int16 fast paths are proven
 * in range; see DESIGN.md sec 4 for the derivation. Kernels that would
 * overflow hand the call to the int64 reference instead of clamping —
 * silently narrowing would be a correctness defect, not an optimisation. */
#define FC_X_SAFE_BITS 15
#define FC_X_SAFE_MAX  ((int32_t)1 << FC_X_SAFE_BITS)

/* |w_i| bound over every symbol (o<=3, T<=4, all units/digits). MEASURED
 * by exhaustive enumeration over all 65,473 encodable symbols in
 * fc_gemv_test T1, which re-derives it on every run and fails if a symbol
 * exceeds it. The loose analytic bound is 2560 (2^o * (T+1) * 2^5 * 2);
 * the true maximum is 160, because the ladder's growth and the sign
 * structure of the unit/digit sets do not stack the way the worst case
 * assumes. The tighter number is what the accumulator-safety argument in
 * fc_gemv_simd.c stands on, so do not relax it without re-running T1. */
#define FC_W_MAX 160

typedef struct fc_kernel fc_kernel;

/* Per-matrix kernel state. Kernels that need no precompute leave it NULL;
 * the dequant family holds its decoded weight cache here and reports the
 * size, so the engine can print the memory that choice costs. */
typedef struct fc_kctx fc_kctx;

/* --- weight code kinds -------------------------------------------------
 * A kernel computes ONE weight code. FC_CODE_HURWITZ is the §3–§7
 * codeword stream (fcs_sym symbols; every kernel above). FC_CODE_TRIT is
 * the ternary tensor-class profile (fspec3/ternary.py; class ids T1/T2):
 * weights are depth-d NAF trit planes, packed five per byte, plane-major,
 * and the exact integer every trit kernel computes is the DOUBLED product
 *
 *     acc2[r] = sum_i  x_i * (2 t1_i + t2_i)      (t2 = 0 on depth-1 rows)
 *
 * so the caller's (>>1, <<e_r) epilogue is the same as for the Hurwitz stream. A kernel
 * of one code is REFUSED for a matrix of the other, never substituted:
 * fc_kctx_new binds Hurwitz kernels, fc_kctx_new_trit binds trit kernels,
 * and `auto` selects within the code (fc_kernel_select_code). */
typedef enum { FC_CODE_HURWITZ = 0, FC_CODE_TRIT = 1 } fc_code;

/* --- serve-time weight residency (spec v4.9 §1) ------------------------
 * HOW coded weights reside when this kernel computes — declared per
 * kernel exactly like multiplier_free and assembled into the engine's
 * conformance record from the SELECTED kernel, so the declaration can
 * never drift from what ran. UNDECLARED (0, the default for any entry
 * that does not set it) may not be cited by any serve-time footprint or
 * speed claim. Found the hard way: a materialized-decoded cache served
 * ~16 bits/weight of traffic regardless of container rate, undeclared,
 * because no slot existed for the fact (2026-08-25). */
typedef enum {
    FC_RES_UNDECLARED = 0,
    FC_RES_IN_REGISTER_DECODE,   /* decode at point of use, transient tile */
    FC_RES_LADDER,               /* select/add/shift over coded symbols    */
    FC_RES_MATERIALIZED_DECODED, /* decoded cache streamed on every use    */
    FC_RES_MATERIALIZED_PARTIAL  /* declared per-tensor split              */
} fc_residency;

/* class name, e.g. "materialized-decoded"; never NULL */
const char *fc_residency_name(fc_residency r);

#define FC_TRIT_MAX_DEPTH 2
#define FC_TRIT_ABSENT    UINT32_MAX

/* A ternary matrix as the reader hands it over (fcs_stream trit_* fields;
 * fc_trit_mat_from_stream fills this). Row r's packed run in plane k
 * (0-based) is plane[k] + ord[k][r] * row_bytes, absent when
 * ord[k][r] == FC_TRIT_ABSENT (row depth <= k). */
typedef struct {
    uint32_t n_rows, n_chunks;                 /* n_w = 4 * n_chunks */
    uint8_t  dmax;                             /* 1..FC_TRIT_MAX_DEPTH */
    uint32_t row_bytes;                        /* ceil(n_w / 5) */
    const uint8_t  *depth;                     /* [n_rows] */
    const uint8_t  *plane[FC_TRIT_MAX_DEPTH];
    const uint32_t *ord[FC_TRIT_MAX_DEPTH];
} fc_trit_mat;

static inline const uint8_t *fc_trit_row(const fc_trit_mat *m, uint32_t r,
                                         unsigned k)
{
    if (k >= m->dmax || m->ord[k][r] == FC_TRIT_ABSENT) return NULL;
    return m->plane[k] + (size_t)m->ord[k][r] * m->row_bytes;
}

struct fc_kernel {
    const char *name;        /* selector: "ref", "lut", "dq", "dq-neon" ... */
    const char *isa;         /* "portable" | "neon" | "avx2" | "avx512" |
                                "vsx" | "zvec"                            */
    const char *family;      /* see header comment                        */
    const char *note;        /* one line, quoted in the conformance record */
    int multiplier_free;     /* 1 = select/add/sub/shift/compare only     */
    fc_residency residency;  /* spec v4.9 serve-time weight residency;
                                0 = UNDECLARED (uncitable)               */
    int residency_bits;      /* working width, materialized classes; 0    */
    int rank;                /* auto-selection preference, higher wins    */
    int (*available)(void);  /* runtime ISA probe; NULL = always          */
    fc_code code;            /* which weight code this kernel computes;
                                0 (the default) = FC_CODE_HURWITZ         */

    /* Resident bytes prepare() WOULD allocate, without allocating them.
     * NULL means none. This exists so a caller can refuse a ruinous
     * allocation BEFORE making it: the dequant family costs 2 bytes per
     * coded weight, which is 8 MiB on a test fixture and ~16 GB on an 8B
     * model — and `auto` picks that family because it is the fastest.
     * Discovering the cost by running out of memory is not a design. */
    size_t (*prepare_bytes)(uint32_t n_rows, uint32_t n_chunks);

    /* Optional per-matrix precompute. NULL means "no state needed".
     * Returns 0 on success. *bytes is the resident cost, for reporting. */
    int  (*prepare)(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    void **state, size_t *bytes);
    void (*release)(void *state);

    /* Per-call scratch, sized from the shape (ladder / lane tables). */
    size_t (*scratch_bytes)(uint32_t n_rows, uint32_t n_chunks);

    /* Compute rows [r0, r1) only. The prepared `state` is READ-ONLY
     * during a call and `acc` writes are row-disjoint, so several threads
     * may share one context provided each passes its own `scratch`. That
     * is the whole basis of the threading contract: threads change which
     * rows a core computes, never how any row is computed. */
    void (*gemv)(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                 uint32_t r0, uint32_t r1,
                 const int32_t *x, int64_t *acc, void *state, void *scratch);

    /* FC_CODE_TRIT kernels fill THESE slots instead (and leave the fcs_sym
     * slots NULL); same contracts as their Hurwitz-stream counterparts. */
    size_t (*prepare_bytes_trit)(const fc_trit_mat *m);
    int    (*prepare_trit)(const fc_trit_mat *m, void **state, size_t *bytes);
    size_t (*scratch_bytes_trit)(const fc_trit_mat *m);
    void   (*gemv_trit)(const fc_trit_mat *m, uint32_t r0, uint32_t r1,
                        const int32_t *x, int64_t *acc, void *state,
                        void *scratch);
    /* OPTIONAL asynchronous path (GPU kernels). Enqueue the SAME exact
     * GEMV on `stream`: read x_pinned, write all rows into acc_pinned,
     * no synchronisation. Both pointers are pinned host memory owned by
     * the fc_group and stay valid until fc_group_sync. NULL = no async
     * path; fc_group_gemv then falls back to the synchronous gemv, so
     * engine code is unconditional. Caller guarantees |x| is inside the
     * int16 gate. Appended last so existing initializers stay valid. */
    int (*gemv_async)(void *state, uint32_t n_rows, uint32_t n_chunks,
                      const int32_t *x_pinned, int64_t *acc_pinned,
                      void *stream);

    /* OPTIONAL wide-activation path for the EXACT-PROFILE core (spec
     * v4.5): x arrives as FOUR signed limb planes (base 2^31, balanced,
     * |limb| <= 2^30 — the caller's contract, from a <=94-bit aligned
     * pinned-width mantissa) and the kernel writes four int64
     * accumulator planes, reading the weights ONCE. Products are
     * <= 2^38 and a row sums in < 2^52, so int64 is exact. The 2^38
     * rests on FC_W_MAX = 160 — a Hurwitz-order fact (unit/digit norms
     * + sqrt-2 beta growth), re-measured every T1 run; the widths also
     * survive the structure-free analytic bound 2560 (products 2^41.3,
     * rows 2^55.4), so exactness does not depend on the algebraic
     * tightening. NULL = use the portable wide reference in
     * fc_gemv_wide(). Appended last. */
    int (*gemv_wide)(void *state, uint32_t n_rows, uint32_t n_chunks,
                     const int32_t *x4, int64_t *acc4);

    /* OPTIONAL row-ranged wide path (CPU kernels): same contract as
     * gemv_wide but computing rows [r0, r1) only, so the CALLER can
     * thread it exactly like fc_gemv_rows — state read-only, acc4
     * writes row-disjoint across the four planes. This is how the
     * exact-profile core reaches multi-core CPU speed. Appended last. */
    int (*gemv_wide_rows)(void *state, uint32_t n_rows, uint32_t n_chunks,
                          uint32_t r0, uint32_t r1,
                          const int32_t *x4, int64_t *acc4);

    /* N-plane int16 wide GEMV over rows [r0, r1): xp is plane-major
     * int16 (xp[p*4*n_chunks + j], |xp| <= 2^14 balanced 15-bit limbs),
     * acc plane-major int64 (acc[p*n_rows + r]). The int16 form is what
     * lets the SIMD multiply-accumulate units (vpmaddwd class) carry
     * the exact-profile datapath — the 31-bit 4-plane form above is
     * traffic-optimal but scalar. Same exactness contract: per-plane
     * row sums are exact int64; the caller recombines with 15-bit
     * shifts in i128. Appended last (trailing-only rule). */
    int (*gemv_wide16_rows)(void *state, uint32_t n_rows, uint32_t n_chunks,
                            uint32_t r0, uint32_t r1,
                            const int16_t *xp, uint32_t nplanes,
                            int64_t *acc);

    /* OPTIONAL token-BATCHED rows for the PREFILL/batched-serving path
     * (2026-09-05, for the AMX tile datapath — Ardent's line): xb is
     * token-major int32 (xb[token*(4*n_chunks) + j], |x| inside the
     * int16 gate), acc token-major int64 (acc[token*n_rows + r]), rows
     * [r0,r1) row-disjoint so the caller threads it exactly like
     * gemv_rows. The batch dimension M=n_tokens is what fills the AMX
     * tiles (single-token decode is the M=1 parity case, which is why
     * the tile kernels implement THIS and not gemv_wide16_rows). NULL =
     * no batch path; fc_gemv_batch_rows then returns -1 and the caller
     * loops the per-token path (so it knows what ran). Appended last. */
    int (*gemv_batch_rows)(void *state, uint32_t n_rows, uint32_t n_chunks,
                           uint32_t r0, uint32_t r1,
                           const int32_t *xb, uint32_t n_tokens,
                           int64_t *acc);

    /* OPTIONAL device-resident batch entry (GPU kernels; the resident
     * batch spine, 2026-09-06): xb and acc are DEVICE pointers
     * (token-major, same shapes as gemv_batch_rows, whole row range),
     * work enqueued on `stream` (NULL = default), NO synchronisation
     * and no host transfers inside. The CALLER owns the int16 gate
     * (checked on device before calling) and synchronises before
     * reading acc. NULL / -1 = no device path; the caller falls back
     * to the host batch entry — never emulated here, so the fast path
     * stays honest about what ran. Appended last. */
    int (*gemv_batch_dev)(void *state, uint32_t n_rows, uint32_t n_chunks,
                          const int32_t *d_xb, uint32_t n_tokens,
                          int64_t *d_accb, void *stream);
};

/* Exact 4-limb GEMV for the pinned-width profile arithmetic: x4 and
 * acc4 are plane-major (x4[p*4*n_chunks + j], acc4[p*n_rows + r]).
 * Uses the kernel's gemv_wide when present, else an exact portable
 * int64 decode loop. Caller guarantees |x4| <= 2^30. */
void fc_gemv_wide(fc_kctx *c, const int32_t *x4, int64_t *acc4);

/* Rows [r0, r1) of the wide GEMV. Thread-safe on one context for
 * disjoint ranges (no scratch involved). Falls back: kernel's
 * gemv_wide_rows, else gemv_wide when the range is the whole matrix,
 * else the portable exact reference. */
void fc_gemv_wide_rows(fc_kctx *c, const int32_t *x4, int64_t *acc4,
                       uint32_t r0, uint32_t r1);

/* Rows [r0, r1) of the N-plane int16 wide GEMV (see gemv_wide16_rows).
 * Returns 0 if a kernel served it, -1 if this kernel has no int16
 * wide path (caller falls back to the 31-bit form — NEVER emulated
 * here, so the fast path stays honest about what ran). */
int fc_gemv_wide16_rows(fc_kctx *c, const int16_t *xp, uint32_t nplanes,
                        int64_t *acc, uint32_t r0, uint32_t r1);

/* Token-batched rows (see gemv_batch_rows): returns 0 if a kernel
 * served it, -1 if this kernel has no batch path (caller loops the
 * per-token path — never emulated here, so the fast path stays honest
 * about what ran). The prefill/AMX entry point. */
int fc_gemv_batch_rows(fc_kctx *c, const int32_t *xb, uint32_t n_tokens,
                       int64_t *acc, uint32_t r0, uint32_t r1);

/* Device-resident token batch (see gemv_batch_dev): 0 if served, -1 if
 * this kernel has no device path. Pointers are device memory; caller
 * gates and synchronises. */
int fc_gemv_batch_dev(fc_kctx *c, const int32_t *d_xb, uint32_t n_tokens,
                      int64_t *d_accb, void *stream);

/* --- grouped GEMV: one sync point for several matmuls ------------------
 * The per-call contract (host pointers, implicit sync) costs a full GPU
 * round trip per matrix — measured at ~93% of decode wall-clock on a
 * real 3B. A group enqueues consecutive GEMVs whose results are not
 * needed yet (q/k/v on one input; gate/up on one input) and pays ONE
 * synchronisation. Exactness is untouched: same kernels, same integer
 * accumulators; kernels with no async path (all CPU kernels, dq-metal
 * today) simply run synchronously inside fc_group_gemv, so the engine
 * code path is identical on every build. Single-threaded by contract;
 * acc contents are defined only after fc_group_sync. A given kctx may
 * be enqueued at most once per group (its device buffers would alias). */
#define FC_GROUP_MAX 8
typedef struct fc_group fc_group;
fc_group *fc_group_new(void);
void      fc_group_free(fc_group *g);
/* Enqueue: x is copied out before returning (caller may reuse it).
 * acc must stay valid until fc_group_sync. Returns 0. */
int       fc_group_gemv(fc_group *g, fc_kctx *c,
                        const int32_t *x, int64_t *acc);
void      fc_group_sync(fc_group *g);

/* --- registry ---------------------------------------------------------- */

int              fc_kernel_count(void);
const fc_kernel *fc_kernel_at(int i);

/* Pick a kernel. name NULL or "" reads FC_KERNEL from the environment;
 * failing that, the highest-ranked AVAILABLE kernel. name "auto" forces
 * the auto path. Returns NULL with a message in err if the named kernel is
 * unknown or not available on this CPU — never a silent downgrade. */
const fc_kernel *fc_kernel_select(const char *name, char *err, size_t errlen);

/* The same, restricted to one weight code: a named kernel of the OTHER
 * code is refused with a reason (never substituted); "auto" / no name
 * picks the highest-ranked available kernel OF THAT CODE.
 * fc_kernel_select(name) == fc_kernel_select_code(FC_CODE_HURWITZ, name). */
const fc_kernel *fc_kernel_select_code(fc_code code, const char *name,
                                       char *err, size_t errlen);

const char *fc_kernel_name(const fc_kernel *k);

/* The kernel's weight code, for consumers that hold fc_kernel opaquely
 * (the Rust core): NULL-safe, defaults to FC_CODE_HURWITZ. */
fc_code fc_kernel_code_of(const fc_kernel *k);

/* "name/isa (family; multiplier-free: yes|no)" */
void fc_kernel_describe(const fc_kernel *k, char *buf, size_t n);

/* --- bound kernel + matrix -------------------------------------------- */

/* Binds a kernel to one coded matrix: runs prepare(), owns the scratch.
 * syms must outlive the context. Not thread-safe (scratch is shared);
 * use one context per thread. */
fc_kctx *fc_kctx_new(const fc_kernel *k, const fcs_sym *syms,
                     uint32_t n_rows, uint32_t n_chunks,
                     char *err, size_t errlen);
/* Binds a FC_CODE_TRIT kernel to one ternary matrix. `m` and everything
 * it points to must outlive the context (the reader's fcs_stream owns the
 * planes; fc_trit_mat_from_stream borrows them). A Hurwitz kernel is
 * refused here, exactly as a trit kernel is refused by fc_kctx_new. */
fc_kctx *fc_kctx_new_trit(const fc_kernel *k, const fc_trit_mat *m,
                          char *err, size_t errlen);
void     fc_kctx_free(fc_kctx *c);
size_t   fc_kctx_bytes(const fc_kctx *c);   /* resident precompute cost */
const fc_kernel *fc_kctx_kernel(const fc_kctx *c);
fc_code  fc_kctx_code(const fc_kctx *c);

/* acc[0..n_rows-1] = the exact doubled inner products, using the
 * context's own scratch. Single-threaded convenience wrapper. */
void     fc_gemv(fc_kctx *c, const int32_t *x, int64_t *acc);

/* Rows [r0, r1) only, with caller-supplied scratch of at least
 * fc_kctx_scratch_bytes(). Safe to call concurrently on ONE context from
 * several threads when the ranges are disjoint and each thread passes a
 * distinct scratch buffer. Passing NULL uses the context's own scratch,
 * which is NOT safe to share. */
void     fc_gemv_rows(fc_kctx *c, const int32_t *x, int64_t *acc,
                      uint32_t r0, uint32_t r1, void *scratch);

/* Scratch a caller must provide to fc_gemv_rows for this matrix. */
size_t   fc_kctx_scratch_bytes(const fc_kctx *c);

/* --- shared helpers (used by kernels and by the test harness) ---------- */

/* Explicit integer 4-vector of a symbol: w = 2 * 2^o * V. Zero symbol
 * gives w = {0,0,0,0}. This is the dequantised weight, exactly. */
void fc_decode_w(const fcs_sym *s, int32_t w[4]);

/* The normative scalar reference: the fcs_kernel.c ladder, row by row. */
void fc_gemv_ref_raw(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                     void *state, void *scratch);

int32_t fc_absmax(const int32_t *x, size_t n);

/* Ternary helpers. The normative trit reference is fcs_trit_row_dot2
 * (runtime/codec/fcs_kernel.c) row by row; this wraps it over [r0,r1). */
void fc_gemv_trit_ref_raw(const fc_trit_mat *m, uint32_t r0, uint32_t r1,
                          const int32_t *x, int64_t *acc, void *state,
                          void *scratch);
/* Borrow a reader's ternary stream as a kernel matrix. Returns 0, or -1
 * if the stream is not ternary. */
int fc_trit_mat_from_stream(const fcs_stream *s, fc_trit_mat *m);

/* --- runtime ISA detection -------------------------------------------- */
int fc_cpu_has_neon(void);
int fc_cpu_has_avx2(void);
int fc_cpu_has_avx512(void);
int fc_cpu_has_vsx(void);
int fc_cpu_has_zvec(void);
const char *fc_cpu_name(void);   /* build-target ISA string */

#endif /* FC_GEMV_H */

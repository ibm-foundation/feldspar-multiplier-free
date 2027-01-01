/* feldspar_algos.c — three interchangeable skeleton-GEMV row kernels.
 *   ALGO 0 bitsliced : staged plane circuit (111 ops/plane-set), portable u64
 *   ALGO 1 vperm     : byte-per-lane labels; stage tables applied with GCC
 *                      __builtin_shuffle, which lowers to pshufb/vpermb (x86),
 *                      TBL (arm64), vperm (POWER, s390x)
 *   ALGO 2 collapse  : flat ANF for exactly the accumulator's planes
 *                      (k, half, one, sgn) from the 12 input bits — no
 *                      intermediate product label
 * All three share the exponent-bucket popcount accumulator and the residual
 * side loop, and must agree bit-exactly with the scalar table path. */
#include "feldspar.h"
#include "feldspar_gen.h"
#include "feldspar_gen2.h"
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#define POPC(x) ((int64_t)__builtin_popcountll(x))

typedef uint8_t v16 __attribute__((vector_size(16)));

/* ---- shared: exponent-bucket accumulation over class planes -------------- */
static inline int64_t bucket_acc(const fs_acts *a, int w, int kw,
                                 uint64_t kp, uint64_t half, uint64_t one, uint64_t sgn) {
    const uint64_t base = a->valid[w] & ~a->occ[w];
    const uint64_t t0 = a->tp[0][w], t1 = a->tp[1][w], t2 = a->tp[2][w];
    int64_t acc = 0;
    for (int v = 0; v < 8; v++) {
        uint64_t eq = base & ((v & 1) ? t0 : ~t0) & ((v & 2) ? t1 : ~t1) & ((v & 4) ? t2 : ~t2);
        if (!eq) continue;
        for (int kb = 0; kb < 2; kb++) {
            uint64_t mm = eq & (kb ? kp : ~kp);
            if (!mm) continue;
            int e = v + kb + kw;
            int64_t d1 = POPC(one & ~sgn & mm) - POPC(one & sgn & mm);
            int64_t dh = POPC(half & ~sgn & mm) - POPC(half & sgn & mm);
            acc += (d1 << (e + 2)) + (dh << (e + 1));
        }
    }
    return acc;
}

/* Residual select-add, branchless NEON: negate where the codebook coord
 * is negative, zero where it is 0, and count |coord|==2 lanes twice
 * (their <<1) by a second masked sum — no per-coordinate branches, and
 * bit-exact vs the scalar loop (sums are widened to 64-bit before any
 * addition, so no int32 overflow for any in-format rho). */
#if defined(__aarch64__)
__attribute__((unused))
static inline int64_t select_add_v(const int32_t rho[4], const int8_t *vp) {
    int32_t ew;
    memcpy(&ew, vp, 4);
    int16x8_t e16 = vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(ew)));
    int32x4_t e32 = vmovl_s16(vget_low_s16(e16));
    int32x4_t r   = vld1q_s32(rho);
    uint32x4_t mz   = vceqq_s32(e32, vdupq_n_s32(0));
    uint32x4_t mneg = vcltq_s32(e32, vdupq_n_s32(0));
    uint32x4_t m2   = vceqq_s32(vabsq_s32(e32), vdupq_n_s32(2));
    int32x4_t t = vbslq_s32(mneg, vnegq_s32(r), r);
    t = vbicq_s32(t, vreinterpretq_s32_u32(mz));
    int64_t s = vaddlvq_s32(t);
    s += vaddlvq_s32(vandq_s32(t, vreinterpretq_s32_u32(m2)));
    return s;
}
#endif

/* x86 SSE4.1 counterpart of select_add_v: same branchless select/negate/
 * double-and-sum, so it is bit-exact vs both the NEON path and the scalar
 * loop. Only 4 int32 lanes are needed, so 128-bit is the right width; the
 * doubling is a second masked sum, as on ARM. (The scalar fallback below
 * was the only x86 path before this — that is a ~10x lossless-mode cost at
 * ~100% residual occupancy, which is the unstructured worst case.) */
#if defined(__x86_64__) || defined(__i386__)
__attribute__((unused))
static inline int64_t select_add_v_x86(const int32_t rho[4], const int8_t *vp) {
    int32_t ew;
    memcpy(&ew, vp, 4);
    __m128i e8  = _mm_cvtsi32_si128(ew);
    __m128i e32 = _mm_cvtepi8_epi32(e8);              /* sign-extend 4x int8 */
    __m128i r   = _mm_loadu_si128((const __m128i *)rho);
    __m128i zero = _mm_setzero_si128();

    __m128i mz   = _mm_cmpeq_epi32(e32, zero);        /* vp[c] == 0        */
    __m128i mneg = _mm_cmpgt_epi32(zero, e32);        /* vp[c] <  0        */
    __m128i m2   = _mm_cmpeq_epi32(_mm_abs_epi32(e32), _mm_set1_epi32(2));

    __m128i tneg = _mm_sub_epi32(zero, r);            /* -rho              */
    __m128i tsel = _mm_blendv_epi8(r, tneg, mneg);    /* negate where <0   */
    __m128i tv   = _mm_andnot_si128(mz, tsel);        /* zero where vp==0  */

    /* widen to 64-bit BEFORE summing, exactly as the NEON path does */
    __m128i lo = _mm_cvtepi32_epi64(tv);
    __m128i hi = _mm_cvtepi32_epi64(_mm_srli_si128(tv, 8));
    __m128i sum = _mm_add_epi64(lo, hi);

    __m128i td   = _mm_and_si128(tv, m2);             /* the <<1 half      */
    __m128i dlo  = _mm_cvtepi32_epi64(td);
    __m128i dhi  = _mm_cvtepi32_epi64(_mm_srli_si128(td, 8));
    sum = _mm_add_epi64(sum, _mm_add_epi64(dlo, dhi));

    return (int64_t)_mm_extract_epi64(sum, 0) + (int64_t)_mm_extract_epi64(sum, 1);
}
#endif


/* ---- multiplier-free residual select-add: mask tables ---------------------
 * FS_ELT values are in {0,+-1,+-2}. Precomputing per-label sign / nonzero /
 * doubling masks turns the per-coordinate branches (`if (!wv) continue`,
 * `if (wv==2||wv==-2)`) into straight-line XOR/SUB/AND/ADD. With random
 * labels those branches mispredict constantly, which dominated the row.
 * Strictly select/negate/shift/add — no multiply (spec 10 invariant).
 * Built once on first use; identical values on every ISA.               */
static int32_t FS_ESGN[64][4], FS_ENZ[64][4], FS_EDBL[64][4];
static void fs_rt_tables(void) {
    for (int p = 0; p < 64; p++)
        for (int c = 0; c < 4; c++) {
            int v = FS_ELT[p][c];
            FS_ESGN[p][c] = (v < 0) ? -1 : 0;
            FS_ENZ [p][c] = (v != 0) ? -1 : 0;
            FS_EDBL[p][c] = (v == 2 || v == -2) ? -1 : 0;
        }
}
/* one-time init without requiring a call from the engine */
static int fs_rt_ready;
static inline void fs_rt_once(void) { if (!fs_rt_ready) { fs_rt_tables(); fs_rt_ready = 1; } }

/* 4-coordinate branchless select-add: (rho ^ sgn) - sgn, masked, plus a
 * second masked add for the doubling. Bit-exact vs the branchy scalar loop. */
static inline int64_t fs_sa_mask(const int32_t rh[4], int p) {
    /* Sum the four masked coordinates in int32 lanes, then widen ONCE.
     * |rho| <= 2^15 by format and the doubling adds one bit, so |sum| < 2^19
     * -- no int32 overflow for any in-format residual. Avoiding the per-lane
     * widen + cross-lane extract is worth 1.43x on Xeon (SSE extract latency)
     * and 1.18x on Apple; measured, both ISAs prefer this form. */
#if defined(__x86_64__) || defined(__i386__)
    __m128i r  = _mm_loadu_si128((const __m128i *)rh);
    __m128i sg = _mm_loadu_si128((const __m128i *)FS_ESGN[p]);
    __m128i nz = _mm_loadu_si128((const __m128i *)FS_ENZ[p]);
    __m128i db = _mm_loadu_si128((const __m128i *)FS_EDBL[p]);
    __m128i x  = _mm_and_si128(_mm_sub_epi32(_mm_xor_si128(r, sg), sg), nz);
    __m128i v  = _mm_add_epi32(x, _mm_and_si128(x, db));      /* + doubling */
    __m128i s  = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return (int64_t)_mm_cvtsi128_si32(s);
#elif defined(__aarch64__)
    int32x4_t r  = vld1q_s32(rh);
    int32x4_t sg = vld1q_s32(FS_ESGN[p]);
    int32x4_t nz = vld1q_s32(FS_ENZ[p]);
    int32x4_t db = vld1q_s32(FS_EDBL[p]);
    int32x4_t x  = vandq_s32(vsubq_s32(veorq_s32(r, sg), sg), nz);
    return (int64_t)vaddvq_s32(vaddq_s32(x, vandq_s32(x, db)));
#else
    int32_t s = 0;
    for (int c = 0; c < 4; c++) {
        int32_t x = ((rh[c] ^ FS_ESGN[p][c]) - FS_ESGN[p][c]) & FS_ENZ[p][c];
        s += x + (x & FS_EDBL[p][c]);
    }
    return (int64_t)s;
#endif
}

/* ---- residual LUT (T-MAC-style), corrected ---------------------------------
 * The residual path recomputes, per row, a per-chunk value indexed by the
 * WEIGHT label. A GEMV holds the activation tensor fixed and sweeps rows, so
 * that value can be tabulated once per chunk and looked up:
 *
 *   LUT[k][w] = <rho_i, ELT[LMUL[vlab_i][w]]> << (texp_i + carry(LMUL[..]))
 *   row r     = ( sum_k LUT[k][ wlab[r][i_k] ] ) << kw[r]
 *
 * Collapses a 3-deep dependent load chain (vlab -> FS_LMUL -> mask table) into
 * ONE load, folding texp and the label-multiply carry into the entry. The
 * per-row kw is a common factor and shifts out at the end.
 *
 * Bit-exact vs residual_tail_direct(): same operands, same shifts; int64
 * addition is associative here (no saturation). Multiplier-free: fs_sa_mask is
 * select/negate/shift/add and the shift is a shift.
 *
 * FIVE THINGS THIS GETS RIGHT (an earlier version got each wrong):
 *  1. Generation counter, not a pointer compare. M->acts is rewritten IN PLACE
 *     by code_into(), so the pointer is stable while contents change -- a
 *     pointer guard silently serves a stale table. Callers bump the generation
 *     whenever the activation tensor changes; consecutive GEMVs against the
 *     SAME acts (wq/wk/wv) then reuse one build instead of rebuilding thrice.
 *  2. Amortization gate. Build is nocc*64 entries, lookup is nocc per row, so
 *     the table only pays when rows >> 64. w_down has nc = DFF/4 (4x the chunks
 *     at the same row count) and never amortizes -- the gate excludes it.
 *  3. int32 entries. |value| < 2^26 by format (|rho| <= 2^15, <=4 terms,
 *     doubling, then << (texp+carry) <= 8), so int32 is exact and halves the
 *     footprint vs int64 -- 256B/chunk instead of 512B. Measured 11% faster
 *     standalone. Accumulation stays int64.
 *  4. Dense and indirect are separate loops. `dense ? k : occ_idx[k]` inside
 *     the hot loop re-evaluates a loop-invariant every lane.
 *  5. Concurrency contract stated: build between barriers only (see below).
 *
 * THREAD SAFETY: fs_lut_build() must be called from ONE thread while no worker
 * is inside residual_tail() -- i.e. before the fan-out, after the join. The
 * table is read-only during the row loop. This is not enforced; it is the
 * caller's contract, and run_job()'s barrier satisfies it.                   */
#ifndef FS_LUT_MIN_ROWS
#define FS_LUT_MIN_ROWS 64      /* degenerate-case floor; A/B arm overrides */
#endif

static int32_t *FS_LUT;          /* [nocc][64] */
static int      FS_LUT_CAP;      /* entries allocated */
static uint64_t FS_LUT_GEN;      /* generation the table was built for */
static int      FS_LUT_NOCC;     /* nocc it was built for */
static uint64_t FS_ACTS_GEN = 1; /* bumped by the caller on acts change */

void fs_acts_touch(void) { FS_ACTS_GEN++; }      /* invalidate the table */

/* Split so the caller can parallelise: fs_lut_prepare() does the allocation and
 * generation bookkeeping (single-threaded, cheap), fs_lut_fill() does the O(n*64)
 * work for a slice of chunks and is safe to call concurrently -- slices write
 * disjoint rows of the table. fs_lut_build() keeps the serial path for callers
 * without a thread pool.
 *
 * Why: the build is single-threaded while the row loop is not. At 48 threads the
 * lookup got ~6x faster and the build did not, so the serial fraction dominated
 * (measured: LUT +45% at 8 threads, -14% at 48). Amdahl, not a LUT defect. */
int fs_lut_prepare(const fs_acts *a, int rows) {
    fs_rt_once();
    const int n = a->nocc;
    if (n <= 0 || rows < FS_LUT_MIN_ROWS) { FS_LUT_GEN = 0; return 0; }
    if (FS_LUT_GEN == FS_ACTS_GEN && FS_LUT_NOCC == n && FS_LUT) return 0; /* reuse */
    if (FS_LUT_CAP < n * 64) {
        free(FS_LUT);
        FS_LUT = (int32_t *)malloc((size_t)n * 64 * sizeof(int32_t));
        FS_LUT_CAP = FS_LUT ? n * 64 : 0;
        if (!FS_LUT) { FS_LUT_GEN = 0; return 0; }
    }
    return 1;                      /* caller must now fill, then commit */
}
void fs_lut_fill(const fs_acts *a, int k0, int k1) {
    const int n = a->nocc;
    const int dense = (n == a->nc);
    for (int k = k0; k < k1; k++) {
        const int i = dense ? k : a->occ_idx[k];
        const uint8_t vl = a->vlab[i];
        const int32_t *rh = a->rho[i];
        const int te = a->texp[i];
        int32_t *row = FS_LUT + (size_t)k * 64;
        for (int w = 0; w < 64; w++) {
            /* weight zero symbol: no contribution (plane path zeroes via
             * FS_RECLASS) — mandatory since octave-partitioned 2-stage
             * containers put zero symbols in the complementary stage */
            if ((w & 3) == 3) { row[w] = 0; continue; }
            const uint8_t pr = FS_LMUL[vl][w];
            row[w] = (int32_t)(fs_sa_mask(rh, pr & 63) << (te + (pr >> 6)));
        }
    }
}
void fs_lut_commit(const fs_acts *a) {
    FS_LUT_GEN = FS_ACTS_GEN; FS_LUT_NOCC = a->nocc;
}
void fs_lut_build(const fs_acts *a, int rows) {      /* serial convenience path */
    if (!fs_lut_prepare(a, rows)) return;
    fs_lut_fill(a, 0, a->nocc);
    fs_lut_commit(a);
}

/* weight zero symbol ((w & 3) == 3): no contribution — the plane path zeroes
 * via FS_RECLASS, and octave-partitioned 2-stage containers legally carry
 * zero symbols in the complementary stage (eea1c17). 0/-1 AND mask keeps the
 * unrolled loops branchless; AND is select, not multiply (spec §10). */
static inline int64_t rt_zmask(uint8_t w) { return -(int64_t)((w & 3) != 3); }

static inline int64_t residual_tail_direct(const fs_acts *a, const fs_mat *m, int r) {
    fs_rt_once();
    const int kw = m->kw[r];
    const uint8_t *wl = m->wlab + (size_t)r * m->nc;
    const int n = a->nocc;
    /* Four independent accumulators: the FS_LMUL -> mask-table -> rho chain is
     * several dependent loads deep, so unrolling overlaps four chains instead
     * of serializing one. int64 addition is associative here (no saturation),
     * so the split accumulators are bit-identical to a sequential sum.
     *
     * Dense fast path: when every lane is occupied (occ_idx == 0..n-1, the
     * unstructured worst case that random and un-regularized activations both
     * hit) the occ_idx indirection is pure overhead -- indexing directly turns
     * four gathers per lane into sequential loads the prefetcher can follow.
     * Measured 1.22x on Apple M2 Pro. Trained, residual-regularized weights
     * are sparse and take the indirect path below. */
    if (n == a->nc) {
        int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 3 < n; i += 4) {
            const uint8_t p0 = FS_LMUL[a->vlab[i]][wl[i]];
            const uint8_t p1 = FS_LMUL[a->vlab[i + 1]][wl[i + 1]];
            const uint8_t p2 = FS_LMUL[a->vlab[i + 2]][wl[i + 2]];
            const uint8_t p3 = FS_LMUL[a->vlab[i + 3]][wl[i + 3]];
            s0 += (fs_sa_mask(a->rho[i],     p0 & 63) << (a->texp[i]     + kw + (p0 >> 6))) & rt_zmask(wl[i]);
            s1 += (fs_sa_mask(a->rho[i + 1], p1 & 63) << (a->texp[i + 1] + kw + (p1 >> 6))) & rt_zmask(wl[i + 1]);
            s2 += (fs_sa_mask(a->rho[i + 2], p2 & 63) << (a->texp[i + 2] + kw + (p2 >> 6))) & rt_zmask(wl[i + 2]);
            s3 += (fs_sa_mask(a->rho[i + 3], p3 & 63) << (a->texp[i + 3] + kw + (p3 >> 6))) & rt_zmask(wl[i + 3]);
        }
        for (; i < n; i++) {
            const uint8_t pr = FS_LMUL[a->vlab[i]][wl[i]];
            s0 += (fs_sa_mask(a->rho[i], pr & 63) << (a->texp[i] + kw + (pr >> 6))) & rt_zmask(wl[i]);
        }
        return (s0 + s1) + (s2 + s3);
    }
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int j = 0;
    for (; j + 3 < n; j += 4) {
        const int i0 = a->occ_idx[j],     i1 = a->occ_idx[j + 1];
        const int i2 = a->occ_idx[j + 2], i3 = a->occ_idx[j + 3];
        const uint8_t p0 = FS_LMUL[a->vlab[i0]][wl[i0]];
        const uint8_t p1 = FS_LMUL[a->vlab[i1]][wl[i1]];
        const uint8_t p2 = FS_LMUL[a->vlab[i2]][wl[i2]];
        const uint8_t p3 = FS_LMUL[a->vlab[i3]][wl[i3]];
        s0 += (fs_sa_mask(a->rho[i0], p0 & 63) << (a->texp[i0] + kw + (p0 >> 6))) & rt_zmask(wl[i0]);
        s1 += (fs_sa_mask(a->rho[i1], p1 & 63) << (a->texp[i1] + kw + (p1 >> 6))) & rt_zmask(wl[i1]);
        s2 += (fs_sa_mask(a->rho[i2], p2 & 63) << (a->texp[i2] + kw + (p2 >> 6))) & rt_zmask(wl[i2]);
        s3 += (fs_sa_mask(a->rho[i3], p3 & 63) << (a->texp[i3] + kw + (p3 >> 6))) & rt_zmask(wl[i3]);
    }
    for (; j < n; j++) {
        const int i = a->occ_idx[j];
        const uint8_t pr = FS_LMUL[a->vlab[i]][wl[i]];
        s0 += (fs_sa_mask(a->rho[i], pr & 63) << (a->texp[i] + kw + (pr >> 6))) & rt_zmask(wl[i]);
    }
    return (s0 + s1) + (s2 + s3);
}

/* Dispatch: LUT when live for this generation+shape, else the direct path.
 * (4) dense and indirect are separate loops -- no per-lane branch. */
static inline int64_t residual_tail(const fs_acts *a, const fs_mat *m, int r) {
    if (FS_LUT_GEN != FS_ACTS_GEN || !FS_LUT || FS_LUT_NOCC != a->nocc)
        return residual_tail_direct(a, m, r);
    const uint8_t *wl = m->wlab + (size_t)r * m->nc;
    const int n = a->nocc;
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int k = 0;
    if (n == a->nc) {                       /* dense: index directly */
        for (; k + 3 < n; k += 4) {
            s0 += FS_LUT[(size_t)k * 64       + wl[k]];
            s1 += FS_LUT[(size_t)(k + 1) * 64 + wl[k + 1]];
            s2 += FS_LUT[(size_t)(k + 2) * 64 + wl[k + 2]];
            s3 += FS_LUT[(size_t)(k + 3) * 64 + wl[k + 3]];
        }
        for (; k < n; k++) s0 += FS_LUT[(size_t)k * 64 + wl[k]];
    } else {                                /* sparse: via occ_idx */
        for (; k + 3 < n; k += 4) {
            s0 += FS_LUT[(size_t)k * 64       + wl[a->occ_idx[k]]];
            s1 += FS_LUT[(size_t)(k + 1) * 64 + wl[a->occ_idx[k + 1]]];
            s2 += FS_LUT[(size_t)(k + 2) * 64 + wl[a->occ_idx[k + 2]]];
            s3 += FS_LUT[(size_t)(k + 3) * 64 + wl[a->occ_idx[k + 3]]];
        }
        for (; k < n; k++) s0 += FS_LUT[(size_t)k * 64 + wl[a->occ_idx[k]]];
    }
    return ((s0 + s1) + (s2 + s3)) << m->kw[r];
}

/* ---- ALGO 0: bitsliced (staged circuit, from feldspar_gen.h) ---------------- */
int64_t fs_row_algo0(const fs_acts *a, const fs_mat *m, int r) {
    const uint64_t *W = m->wpl + (size_t)r * 6 * m->nw;
    int64_t acc = 0;
    for (int w = 0; w < a->nw; w++) {
        uint64_t A[6], B[6], P[6], kp, half, one, sgn;
        for (int b = 0; b < 6; b++) { A[b] = a->pl[b][w]; B[b] = W[(size_t)b * m->nw + w]; }
        fs_bs_label_mul(A, B, P, &kp);
        fs_bs_reclass(P, &half, &one, &sgn);
        acc += bucket_acc(a, w, m->kw[r], kp, half, one, sgn);
    }
    return acc + residual_tail(a, m, r);
}

/* ---- ALGO 1: vperm -------------------------------------------------------- */
static v16 ld16(const uint8_t *p) { v16 v; memcpy(&v, p, 16); return v; }

/* clang has no __builtin_shuffle; on arm64 TBL is the identical operation
 * (every index in this file is pre-masked to 0..15, so the >=16 => 0
 * semantics of TBL is never observed). GCC path unchanged. */
#if defined(__clang__) && defined(__aarch64__)
#include <arm_neon.h>
static inline v16 shuf(v16 tab, v16 idx) {
    return (v16)vqtbl1q_u8((uint8x16_t)tab, (uint8x16_t)idx);
}
#else
static inline v16 shuf(v16 tab, v16 idx) { return __builtin_shuffle(tab, idx); }
#endif

#if defined(__aarch64__)
/* zero-cost views between the generic vector type and NEON's */
static inline uint8x16_t v2n(v16 v) { uint8x16_t n; memcpy(&n, &v, 16); return n; }
static inline v16 n2v(uint8x16_t n) { v16 v; memcpy(&v, &n, 16); return v; }
#endif

void fs_vperm_block16(v16 A, v16 B, uint8_t out[16]) {
    /* returns per-lane byte: bit0 k, bit1 half, bit2 one, bit3 sgn */
    const v16 m1 = A - A + 1, m3 = A - A + 3, m15 = A - A + 15, m31 = A - A + 31;
    v16 PHI = ld16(QZ2_PHI), QS = ld16(QZ2_QSIGN), TA = ld16(QZ2_TRITADD);
    v16 u = A & m31;
#if defined(__aarch64__)
    (void)m15;                      /* only the mux fallback needs it */
    /* 32-byte psi table in one TBL2 — replaces the hi/lo select tree */
    uint8x16x2_t psit = { { v2n(ld16(QZ2_PSI)), v2n(ld16(QZ2_PSI + 16)) } };
    v16 psi = n2v(vqtbl2q_u8(psit, v2n(u)));
#else
    v16 PSI_LO = ld16(QZ2_PSI), PSI_HI = ld16(QZ2_PSI + 16);
    v16 plo = shuf(PSI_LO, u & m15), phi_ = shuf(PSI_HI, u & m15);
    v16 hi = (v16)((u >> 4) & m1);
    v16 psi = (v16)((hi * (v16)(A - A + 255)) & phi_) | (v16)((~(hi * (v16)(A - A + 255))) & plo);
#endif
    v16 bo = (v16)(((B >> 5) & m1) * (v16)(A - A + 255));
    v16 u2 = (bo & psi) | (~bo & u);
    v16 ph = shuf(PHI, (v16)(((u2 & m3) << 2) | ((B >> 2) & m3)));
    v16 cs = (ph >> 2) & m1, q = ph & m3;
    v16 qs = shuf(QS, (v16)((((u2 >> 2) & m3) << 2) | q));
    v16 ta = shuf(TA, (v16)(((u2 & m3) << 2) | (B & m3)));
    v16 carry = (ta >> 2) & m1, rt = ta & m3;
    v16 s = ((u2 >> 4) ^ (B >> 4) ^ cs ^ qs ^ carry) & m1;
    v16 p = ((u2 >> 2) & m3) ^ q;
    v16 k = (A >> 5) & (B >> 5) & m1;
    s ^= k & (p & m1);
    p ^= k;
    v16 o = ((A >> 5) ^ (B >> 5)) & m1;
    v16 code = (o << 5) | (s << 4) | (p << 2) | rt;
#if defined(__aarch64__)
    /* 64-byte reclass table in one TBL4 — replaces the 4-way mux tree */
    uint8x16x4_t rct = { { v2n(ld16(QZ2_RECLASS)),      v2n(ld16(QZ2_RECLASS + 16)),
                           v2n(ld16(QZ2_RECLASS + 32)), v2n(ld16(QZ2_RECLASS + 48)) } };
    v16 rc = n2v(vqtbl4q_u8(rct, v2n(code)));   /* bit0 half, bit1 one, bit2 sgn */
#else
    /* RECLASS[64]: 4 sub-tables selected by code bits 5:4 */
    v16 lo4 = code & m15;
    v16 r0 = shuf(ld16(QZ2_RECLASS), lo4),      r1 = shuf(ld16(QZ2_RECLASS + 16), lo4);
    v16 r2 = shuf(ld16(QZ2_RECLASS + 32), lo4), r3 = shuf(ld16(QZ2_RECLASS + 48), lo4);
    v16 b4 = (v16)(((code >> 4) & m1) * (v16)(A - A + 255));
    v16 b5 = (v16)(((code >> 5) & m1) * (v16)(A - A + 255));
    v16 rlo = (b4 & r1) | (~b4 & r0), rhi = (b4 & r3) | (~b4 & r2);
    v16 rc = (b5 & rhi) | (~b5 & rlo);          /* bit0 half, bit1 one, bit2 sgn */
#endif
    v16 outb = (k) | (rc << 1);                 /* bit0 k, bits1..3 half/one/sgn */
    memcpy(out, &outb, 16);
}

static inline uint64_t pack_bit(const uint8_t by[64], int bit) {
    uint64_t out = 0;
    for (int g = 0; g < 8; g++) {
        uint64_t wq;
        memcpy(&wq, by + 8 * g, 8);
        wq = (wq >> bit) & 0x0101010101010101ULL;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        out |= ((wq * 0x8040201008040201ULL) >> 56) << (8 * g);   /* byte j at bit 56-8j */
#else
        out |= ((wq * 0x0102040810204080ULL) >> 56) << (8 * g);   /* byte j at bit 8j */
#endif
    }
    return out;
}

int64_t fs_row_algo1(const fs_acts *a, const fs_mat *m, int r) {
    const uint8_t *wl = m->wlab + (size_t)r * m->nc;
    int64_t acc = 0;
    for (int w = 0; w < a->nw; w++) {
        uint8_t by[64];
        int base = w * 64;
        for (int g = 0; g < 4; g++) {
            v16 A, B;
            uint8_t ab[16], bb[16];
            for (int i = 0; i < 16; i++) {
                int idx = base + 16 * g + i;
                ab[i] = (idx < a->nc) ? a->vlab[idx] : 0;
                bb[i] = (idx < a->nc) ? wl[idx] : 0;
            }
            memcpy(&A, ab, 16); memcpy(&B, bb, 16);
            fs_vperm_block16(A, B, by + 16 * g);
        }
        uint64_t kp = pack_bit(by, 0), half = pack_bit(by, 1);
        uint64_t one = pack_bit(by, 2), sgn = pack_bit(by, 3);
        acc += bucket_acc(a, w, m->kw[r], kp, half, one, sgn);
    }
    return acc + residual_tail(a, m, r);
}

/* ---- ALGO 2: collapse-plane ----------------------------------------------- */
int64_t fs_row_algo2(const fs_acts *a, const fs_mat *m, int r) {
    const uint64_t *W = m->wpl + (size_t)r * 6 * m->nw;
    int64_t acc = 0;
    for (int w = 0; w < a->nw; w++) {
        /* b[0..5]=B(t0,t1,p0,p1,s,o), b[6..11]=A same order; plane arrays are
           stored o,s,p1,p0,t1,t0 -> reverse */
        uint64_t b[12];
        for (int i = 0; i < 6; i++) {
            b[i] = W[(size_t)(5 - i) * m->nw + w];
            b[6 + i] = a->pl[5 - i][w];
        }
        uint64_t kp, half, one, sgn;
        qz2_collapse(b, &kp, &half, &one, &sgn);
        acc += bucket_acc(a, w, m->kw[r], kp, half, one, sgn);
    }
    return acc + residual_tail(a, m, r);
}

typedef int64_t (*fs_row_fn)(const fs_acts *, const fs_mat *, int);
/* ---- ALGO 3: bitsliced-wide ----------------------------------------------
 * The identical staged circuit on GCC/clang generic vectors: FS_VBYTES/8
 * plane words per operation. 16 bytes = 128 lanes via NEON here; the same
 * code lowers to AVX2 (32B) / AVX-512 (64B) on x86 — including vpternlogq
 * fusion — with no source change. Formulas mirror fs_bs_label_mul /
 * fs_bs_reclass term for term; equivalence is enforced by the bench2
 * cross-verification of every row against the scalar table path. */
#ifndef FS_VBYTES
/* Width is chosen by PLANE COUNT, not by the widest ISA vector available.
 * A row has nw = ceil(in_dim/4/64) plane words: 6 for the 3B-MoE shapes,
 * 2 for pythia-70m. The vector loop needs nw >= FS_VBYTES/8, so AVX-512's
 * 8 lanes never fire at nw=6 -- every row silently fell through to the
 * scalar tail. Measured end-to-end on Xeon 8568Y+ (3B, 4 threads):
 *   16B  7.9 tok/s lossless, 26.4 skeleton   <- best
 *   32B  7.9                 26.2
 *   64B  7.5                 24.3
 * and on Apple M2 Pro: 16B 13.8/50.7, 32B 13.7/44.2, 64B 13.1/38.1.
 * 128-bit is the right default for every shape in use; override explicitly
 * (-DFS_VBYTES=32/64) only for models wide enough to fill the lanes. */
# define FS_VBYTES 16
#endif
#define FS_VLANES (FS_VBYTES / 8)
typedef uint64_t qzv __attribute__((vector_size(FS_VBYTES)));

static inline qzv qzv_ld(const uint64_t *p) { qzv v; memcpy(&v, p, sizeof v); return v; }

static inline int qzv_any(qzv v) {
#if defined(__aarch64__) && FS_VBYTES == 16
    uint64x2_t n; memcpy(&n, &v, 16);
    return vmaxvq_u32(vreinterpretq_u32_u64(n)) != 0;
#else
    uint64_t o = 0;
    for (int i = 0; i < FS_VLANES; i++) o |= v[i];
    return o != 0;
#endif
}

static inline int64_t qzv_popc(qzv v) {
#if defined(__aarch64__) && FS_VBYTES == 16
    uint64x2_t n; memcpy(&n, &v, 16);
    return (int64_t)vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(n)));
#else
    int64_t s = 0;
    for (int i = 0; i < FS_VLANES; i++) s += (int64_t)__builtin_popcountll(v[i]);
    return s;
#endif
}

static inline void fs_bsw_label_mul(const qzv A[6], const qzv B[6],
                                    qzv P[6], qzv *kp) {
    const qzv o2 = B[0];
    /* psi(s,p1,p0,t1,t0) = A[1..5], as in fs_bs_psi */
    const qzv ps0 = A[5] ^ (A[5] & A[3]) ^ A[2] ^ (A[4] & A[2]) ^ (A[3] & A[2]) ^ A[1];
    const qzv ps1 = A[4] ^ A[2];
    const qzv ps2 = A[5] ^ A[3] ^ A[2];
    const qzv ps3 = A[5];
    const qzv ps4 = A[4];
    const qzv s1  = (o2 & ps0) | (~o2 & A[1]);
    const qzv lp1 = (o2 & ps1) | (~o2 & A[2]);
    const qzv lp0 = (o2 & ps2) | (~o2 & A[3]);
    const qzv lt1 = (o2 & ps3) | (~o2 & A[4]);
    const qzv lt0 = (o2 & ps4) | (~o2 & A[5]);
    const qzv rp1 = B[2], rp0 = B[3];
    const qzv qp1 = rp1 ^ (rp0 & lt0) ^ (rp0 & lt1) ^ (rp1 & lt1);
    const qzv qp0 = rp0 ^ (rp0 & lt0) ^ (rp1 & lt0) ^ (rp1 & lt1);
    const qzv qs  = (qp0 & lp0) ^ (qp0 & lp1) ^ (qp1 & lp1);
    const qzv bt1 = B[4], bt0 = B[5];
    const qzv rt1 = bt1 ^ (bt0 & lt0) ^ (bt1 & lt0) ^ lt1 ^ (bt0 & lt1);
    const qzv rt0 = bt0 ^ lt0 ^ (bt1 & lt0) ^ (bt0 & lt1) ^ (bt1 & lt1);
    const qzv tc  = (bt1 & lt0) ^ (bt0 & lt1) ^ (bt1 & lt1);
    qzv s   = s1 ^ B[1] ^ qs ^ tc;
    qzv pp1 = lp1 ^ qp1;
    qzv pp0 = lp0 ^ qp0;
    const qzv k = A[0] & B[0];
    s   ^= k & pp0;
    pp0 ^= k;
    P[0] = A[0] ^ B[0]; P[1] = s; P[2] = pp1; P[3] = pp0; P[4] = rt1; P[5] = rt0;
    *kp = k;
}

static inline void fs_bsw_reclass(const qzv P[6],
                                  qzv *half, qzv *one, qzv *sgn) {
    const qzv o = P[0], s = P[1], p1 = P[2], p0 = P[3], t1 = P[4], t0 = P[5];
    const qzv tau0 = ~t1 & ~t0, tau1 = ~t1 & t0, tau2 = t1 & ~t0;
    *half = ~o & (tau1 | tau2);
    *one  = (tau0 & ~p1 & (o | ~p0)) | (o & tau1 & (p0 ^ p1)) | (o & tau2 & ~p0);
    const qzv g = p0 ^ (p1 & t0) ^ (p0 & p1 & t0) ^ t1 ^ (p0 & t1);
    *sgn = s ^ g;
}

static inline int64_t bucket_acc_w(const fs_acts *a, int w0, int kw,
                                   qzv kp, qzv half, qzv one, qzv sgn) {
    const qzv base = qzv_ld(a->valid + w0) & ~qzv_ld(a->occ + w0);
    const qzv t0 = qzv_ld(a->tp[0] + w0), t1 = qzv_ld(a->tp[1] + w0),
              t2 = qzv_ld(a->tp[2] + w0);
    /* Sign-split planes and the kp/t complements are loop-invariant; hoisting
     * removes most of the 8x2 loop's vector ANDs. The `qzv_any` early exit is
     * kept only on arm64: measured 5.6x there, but on x86 the mispredict costs
     * more than the skipped popcounts (1.64x from dropping it). Identical
     * popcounts/shifts/adds either way -> bit-identical. */
    const qzv op = one & ~sgn, om = one & sgn;
    const qzv hp = half & ~sgn, hm = half & sgn;
    const qzv nkp = ~kp;
    const qzv T0[2] = {~t0, t0}, T1[2] = {~t1, t1}, T2[2] = {~t2, t2};
    int64_t acc = 0;
    for (int v = 0; v < 8; v++) {
        const qzv eq = base & T0[v & 1] & T1[(v >> 1) & 1] & T2[(v >> 2) & 1];
        /* Keep the early exit on both ISAs: with real (sparse) exponent
         * planes most buckets are empty and the branch predicts well, so
         * skipping four popcount pairs wins. The isolated microbench with
         * uniformly random planes suggests otherwise -- that workload has no
         * empty buckets, so it measures the mispredict without the saving. */
        if (!qzv_any(eq)) continue;
        const qzv m0 = eq & nkp, m1 = eq & kp;
        const int e = v + kw;
        acc += ((qzv_popc(op & m0) - qzv_popc(om & m0)) << (e + 2))
             + ((qzv_popc(hp & m0) - qzv_popc(hm & m0)) << (e + 1))
             + ((qzv_popc(op & m1) - qzv_popc(om & m1)) << (e + 3))
             + ((qzv_popc(hp & m1) - qzv_popc(hm & m1)) << (e + 2));
    }
    return acc;
}

int64_t fs_row_algo3(const fs_acts *a, const fs_mat *m, int r) {
    const uint64_t *W = m->wpl + (size_t)r * 6 * m->nw;
    int64_t acc = 0;
    int w = 0;
    for (; w + FS_VLANES <= a->nw; w += FS_VLANES) {
        qzv A[6], B[6], P[6], kp, half, one, sgn;
        for (int b = 0; b < 6; b++) {
            A[b] = qzv_ld(a->pl[b] + w);
            B[b] = qzv_ld(W + (size_t)b * m->nw + w);
        }
        fs_bsw_label_mul(A, B, P, &kp);
        fs_bsw_reclass(P, &half, &one, &sgn);
        acc += bucket_acc_w(a, w, m->kw[r], kp, half, one, sgn);
    }
    for (; w < a->nw; w++) {                      /* scalar tail words */
        uint64_t A[6], B[6], P[6], kp, half, one, sgn;
        for (int b = 0; b < 6; b++) {
            A[b] = a->pl[b][w];
            B[b] = W[(size_t)b * m->nw + w];
        }
        fs_bs_label_mul(A, B, P, &kp);
        fs_bs_reclass(P, &half, &one, &sgn);
        acc += bucket_acc(a, w, m->kw[r], kp, half, one, sgn);
    }
    return acc + residual_tail(a, m, r);
}

/* ---- ALGO 4 sdot: the CONFORMANT dequant control ------------------------
 * Reconstruct the coded activations to int8 DOUBLED Hurwitz coordinates
 * once per tensor (exact: x_dbl = hmul(elt(v), rho) << t, with v =
 * CONJ[stored angle label] — activations live on the half-integer lattice,
 * so doubled coords are the integers), decode weight labels to doubled
 * codebook coordinates, and take an integer dot product. Doubled x doubled
 * is quarter units directly:
 *
 *     y_r = SDOT(x_dbl_int8, w_dbl_int8) << kw   ==   bitops row sum
 *
 * identically — the same ledger, writeside, and attention path then run
 * unchanged, so this is a dequant strategy that is bit-exact (spec §11.1)
 * and simply forfeits multiplier_free. Requires the renorm width cap <= 6
 * so doubled reconstructions fit int8 (enforced by the caller). */
#define FS_SDOT_MAX 8192
static int8_t sdot_x[FS_SDOT_MAX];          /* reconstructed activations */
static const fs_acts *sdot_for = 0;

static inline void hmul_i64(const int64_t x[4], const int64_t y[4],
                            int64_t r[4]) {
    int64_t A = x[0]*y[0] - x[1]*y[1] - x[2]*y[2] - x[3]*y[3];
    int64_t B = x[0]*y[1] + x[1]*y[0] + x[2]*y[3] - x[3]*y[2];
    int64_t C = x[0]*y[2] - x[1]*y[3] + x[2]*y[0] + x[3]*y[1];
    int64_t D = x[0]*y[3] + x[1]*y[2] - x[2]*y[1] + x[3]*y[0];
    r[0] = A >> 1; r[1] = B >> 1; r[2] = C >> 1; r[3] = D >> 1;
}

int fs_sdot_prepare(const fs_acts *a) {
    if (a->nc * 4 > FS_SDOT_MAX) return -1;
    for (int i = 0; i < a->nc; i++) {
        const int8_t *ev = FS_ELT[FS_CONJ[a->vlab[i]]];
        int64_t e4[4] = { ev[0], ev[1], ev[2], ev[3] };
        int64_t rr[4] = { a->rho[i][0], a->rho[i][1],
                          a->rho[i][2], a->rho[i][3] };
        int64_t q4[4];
        hmul_i64(e4, rr, q4);
        for (int c = 0; c < 4; c++) {
            int64_t q = q4[c] << a->texp[i];      /* doubled coords */
            if (q < -128 || q > 127) return -2;   /* needs renorm cap <= 6 */
            sdot_x[4 * i + c] = (int8_t)q;
        }
    }
    sdot_for = a;
    return 0;
}

static int64_t fs_row_sdot(const fs_acts *a, const fs_mat *m, int r) {
    /* caller must have run fs_sdot_prepare(a) since the last writeside */
    (void)a; (void)sdot_for;
    const uint8_t *wl = m->wlab + (size_t)r * m->nc;
    int64_t dot = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int8_t wbuf[FS_SDOT_MAX];
    for (int i = 0; i < m->nc; i++) {
        const int8_t *ev = FS_ELT[wl[i]];
        wbuf[4*i] = ev[0]; wbuf[4*i+1] = ev[1];
        wbuf[4*i+2] = ev[2]; wbuf[4*i+3] = ev[3];
    }
    int n = m->nc * 4, j = 0;
    int32x4_t acc = vdupq_n_s32(0);
    for (; j + 16 <= n; j += 16)
        acc = vdotq_s32(acc, vld1q_s8(sdot_x + j), vld1q_s8(wbuf + j));
    dot = vaddvq_s32(acc);
    for (; j < n; j++) dot += (int64_t)sdot_x[j] * wbuf[j];
#else
    for (int i = 0; i < m->nc; i++) {
        const int8_t *ev = FS_ELT[wl[i]];
        for (int c = 0; c < 4; c++)
            dot += (int64_t)sdot_x[4 * i + c] * ev[c];
    }
#endif
    return dot << m->kw[r];                    /* quarter units */
}

fs_row_fn fs_row_algos[5] = { fs_row_algo0, fs_row_algo1, fs_row_algo2,
                              fs_row_algo3, fs_row_sdot };
const char *fs_algo_names[5] = { "bitsliced", "vperm", "collapse",
                                 "bitsliced-w", "sdot" };

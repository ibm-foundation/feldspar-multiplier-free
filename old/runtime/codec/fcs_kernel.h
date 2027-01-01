/* fcs_kernel.h — the positional datapath kernel (spec §8).
 *
 * SPEC OF RECORD: spec/feldspar-codec-spec-v4.4.tex — the CURRENT spec,
 * codec major 4. This file tracks the current line; it is not pinned to
 * a fixed version, and the one place a version is asserted is
 * spec/conformance.map (see runtime/codec/DESIGN.md §1).
 *
 * The `fcs_` prefix and the `.fs3` extension name the STREAM FORMAT, not
 * a spec major. The format kept its name across the 3→4 codec bump
 * because renaming it would orphan every container already written. Code
 * that is not naming the format does not carry a version — that is the
 * naming rule in runtime/codec/DESIGN.md §5, adopted after this header
 * spent three spec releases claiming to be v3.1.
 *
 * VERSION LOCK still holds in the sense that matters: the v1/v2-era
 * engines under runtime/engines/feldspar and engines/archive are pinned to
 * spec/archive/feldspar-codec-spec-v2.md and share nothing with this
 * kernel.
 *
 * Datapath (spec §8): per activation 4-block, precompute the butterfly
 * ladder y[m] = bbar^m x (each level 2 adds + 2 subs); a chunk inner
 * product is one select-add per symbol against the appropriate level:
 *   <V(t,u,d), x> = <u, y[t+T]> + sum_k <d_k, y[t+k]>,   then << (e+o).
 * Only selection, addition, subtraction, shift, comparison — no
 * multiplier appears on any codec path (spec §1 hard constraint).
 *
 * All inner products are returned DOUBLED (2*<V,x>): weights live in the
 * Hurwitz order so <V,x> is a half-integer; doubling keeps the datapath
 * in exact integers. The final >>1 belongs to the caller's row-exponent
 * epilogue.
 *
 * Accumulator width (spec §8): W >= W_act + (t+T)_max + ceil(log2 K) + 1
 * for row length K chunks; operand magnitude grows at most one bit per
 * ladder level. int64 accumulators here are conservative until G4 closes.
 */
#ifndef FCS_KERNEL_H
#define FCS_KERNEL_H

#include <stdint.h>

/* FCS_SPEC_MAJOR / FCS_SPEC_MINOR were here and said 3 / 1 against a
 * v4.4 spec of record. They were also read by nothing in the tree, so
 * they are DELETED rather than corrected: an unchecked constant that
 * restates a version is a claim with no enforcement behind it, and it
 * will go stale again at the next bump. The version this directory
 * conforms to lives in spec/conformance.map, where the lint checks it
 * (reference/v3/tests/test_conformance_map.py). */

#define FCS_MAX_T 4
#define FCS_LADDER_LEVELS (1 + 1 + FCS_MAX_T)   /* m = 0 .. t+T <= 5 */

/* One chunk symbol, reference (unpacked) form. Tail digit codes are
 * finest-first: d[0] is the finest digit (spec §3). */
typedef struct {
    uint8_t zero;      /* 1 = reserved ZERO symbol; other fields ignored */
    uint8_t o;         /* octave, 0..3, from the row's 4-octave menu     */
    uint8_t t;         /* twist bit                                      */
    uint8_t u;         /* head unit, canonical table index (Appendix A)  */
    uint8_t T;         /* tail length in digits, 0..FCS_MAX_T (v4.1: 4)  */
    uint8_t d[FCS_MAX_T];
} fcs_sym;

/* y[m] = bbar^m x for m = 0..levels-1; y[0] = x. */
void fcs_ladder(const int32_t x[4], int32_t y[][4], int levels);

/* 2 * <2^o V(t,u,d), x> over the precomputed ladder. Exact. */
int64_t fcs_chunk_dot2(const fcs_sym *s, const int32_t y[][4]);

/* --- ternary tensor-class profile datapath (fspec3/ternary.py) ---------
 * Trits are packed five per byte, byte = sum_i (t_i + 1) 3^i. The
 * unpacking is a 243-entry table (built once, off the datapath); the
 * datapath itself is sign-select and add: t = +1 passes x, -1 negates it,
 * 0 skips it, then plane k is weighted 2^(1-k). The DOUBLED row product
 *     acc2 = sum_i x_i (2 t1_i + t2_i)          (t2 = 0 on depth-1 rows)
 * is exact in integers and hands the caller the same (>>1, <<e) epilogue
 * as fcs_chunk_dot2. */
const int8_t (*fcs_trit_table(void))[5];      /* [243][5], trits -1/0/+1 */
static inline int fcs_trit_at(const uint8_t *run, uint32_t i)
{
    return fcs_trit_table()[run[i / 5]][i % 5];
}
/* plane1 required; plane2 NULL for a depth-1 row. n_w = weights per row. */
int64_t fcs_trit_row_dot2(const uint8_t *plane1, const uint8_t *plane2,
                          uint32_t n_w, const int32_t *x);

#endif /* FCS_KERNEL_H */

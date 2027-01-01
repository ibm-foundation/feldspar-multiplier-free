/* fcs_conformance.h — typed attention-treatment declaration for engines
 * on the current codec line (v2 lesson: free-text attn strings allowed vague or
 * missing declarations; this line uses a closed enum vocabulary).
 *
 * EVERY translation unit that constitutes a v3 engine MUST define one
 *   const fcs_attn_conformance <name>_attn = { ... };
 * The repo lint (reference/v3/tests/test_conformance_lint.py) fails the
 * suite if a v3 engine directory lacks one. mf_covers_attn may be 1
 * only when qk, av, and kv are all FCS_ATTN_ON_CODEBOOK, and any
 * FCS_ATTN_SNAPPED axis requires a non-empty quality-cost note; both
 * rules are enforced by the same lint against the initializer.
 */
#ifndef FCS_CONFORMANCE_H
#define FCS_CONFORMANCE_H

typedef enum {
    FCS_ATTN_NONE = 0,          /* no such path exists in this artifact */
    FCS_ATTN_ON_CODEBOOK = 1,
    FCS_ATTN_DEQUANT = 2,
    FCS_ATTN_INT8 = 3,
    FCS_ATTN_FP16 = 4,
    FCS_ATTN_FP32 = 5,
    FCS_ATTN_SNAPPED = 6,       /* lossy fallback: note MUST carry cost */
    FCS_ATTN_EXACT = 7,         /* certified exact interval (beta-string
                                   values, no placement); forfeits the
                                   multiplier-free claim */
} fcs_attn_path;

typedef struct {
    fcs_attn_path qk;           /* Q.K^T operand path        */
    fcs_attn_path av;           /* attn-weights . V path     */
    fcs_attn_path kv;           /* stored KV-cache format    */
    int mf_covers_attn;         /* 1 only if all three on-codebook */
    const char *note;           /* quality cost if snapped; "" else */
} fcs_attn_conformance;

#endif /* FCS_CONFORMANCE_H */

/* lm.h — the shared transformer core every current-line LM engine is
 * built from.
 *
 * SPEC OF RECORD: spec/feldspar-codec-spec-v4.4.tex.
 * DESIGN SPEC: runtime/lm/DESIGN.md.
 *
 * WHY THIS EXISTS. `llama` and `mup` were ~90% the same C: the same
 * container loading, the same coded GEMV, the same RMSNorm/RoPE/attention/
 * SwiGLU, the same eval and generate loops. Two copies means two places
 * for a bug and two conformance stories, and the copies had ALREADY
 * diverged — one of them never reached the kernel layer at all, so it
 * could not take a --kernel flag and its conformance record was a fixed
 * string. One core, one set of flags, one declaration mechanism.
 *
 * ARCHITECTURE IS DATA. A model family is an `lm_arch` record read from
 * `arch.json`, not a code path chosen at compile time. Dense vs MoE,
 * full vs sliding attention, sinks, and the muP scalars are all fields.
 * Adding muP dense after 4.1 is a record; adding a size is a record.
 *
 * WHAT IS ON THE CODEC: every weight matmul — attention q/k/v/o, dense
 * gate/up/down, every MoE expert's gate/up/down, and the shared expert —
 * through fc_gemv, so the datapath is a runtime flag and every kernel is
 * bit-exact to every other. What stays fp32 is declared, per engine.
 *
 * Dependency direction: codec <- kernels/gemv <- lm <- engines.
 */
#ifndef LM_H
#define LM_H

#include <stddef.h>
#include <stdint.h>

#include "../kernels/gemv/fc_gemv.h"
#include "../codec/fcs_read.h"

/* ------------------------------------------------------------- arch */

typedef enum { LM_MLP_DENSE = 0, LM_MLP_MOE = 1 } lm_mlp_kind;

/* A muP scalar that the record did not supply. MuP REQUIRES all four
 * and refuses to start without them; Llama has no muP scalars at all and
 * uses the identity, with the classical 1/sqrt(head_dim) attention scale.
 * The distinction is per family, declared in lm_family_defaults(). */
#define LM_MUP_ABSENT (-1.0f)

typedef struct {
    char  family[40];        /* "llama" | "mup-dense" | "mup-moe" |
                                "mup-moe-swa"                          */
    int   L, D, H, KVH, DH, FF, V;
    float eps, rope_theta;
    int   tied;

    /* muP. attn_mult == LM_MUP_ABSENT means "use 1/sqrt(DH)". */
    float emb_mult, attn_mult, res_mult, logit_scale;

    /* MLP */
    lm_mlp_kind mlp;
    int   n_experts, top_k, shared_ff;

    /* Attention shape: sliding window and attention sinks (sliding-window). */
    int      sliding_window;   /* 0 = every layer is full attention      */
    uint8_t *layer_sliding;    /* [L], 1 = sliding; NULL = all full      */
    int      has_sinks;        /* per-(layer,head) LSE sink scaling      */

    int   ctx;
} lm_arch;

/* Per-family requirements and defaults: which fields are mandatory, and
 * what a family means when a field is silent. Returns 0, or -1 with a
 * message in err for an unknown family. */
int  lm_family_defaults(const char *family, lm_arch *a, char *err, size_t errlen);

/* Read arch.json (or a raw HF config.json) from a container directory.
 * A mandatory field that is absent is a HARD ERROR naming the field —
 * never a default. See DESIGN.md §2 for why. */
int  lm_arch_load(const char *dir, lm_arch *a, char *err, size_t errlen);
void lm_arch_free(lm_arch *a);
void lm_arch_print(const lm_arch *a, const char *engine);

/* ------------------------------------------------------------ model */

typedef struct lm_model lm_model;

/* Load a container and bind every coded tensor to `kernel` (NULL = the
 * FC_KERNEL environment variable, else the best available). */
lm_model *lm_open(const char *dir, const lm_arch *a, const char *kernel,
                  char *err, size_t errlen);
void      lm_close(lm_model *m);

const fc_kernel *lm_kernel(const lm_model *m);
/* Ternary tensor-class profile: the kernel bound to the container's
 * ternary (class T1/T2) tensors, NULL if it has none; and how many. The
 * engine's conformance record must name BOTH datapaths when both ran. */
const fc_kernel *lm_kernel_trit(const lm_model *m);
int              lm_n_ternary(const lm_model *m);
size_t           lm_kernel_bytes(const lm_model *m);
long             lm_grid_clips(const lm_model *m);
const lm_arch   *lm_model_arch(const lm_model *m);

/* Rebind every coded tensor to a different kernel, in place. Used by the
 * parity check: the same loaded model, a different datapath. */
int lm_rebind(lm_model *m, const fc_kernel *k, char *err, size_t errlen);

/* One token. logits may be NULL to advance the KV cache without paying
 * for the output projection. */
void lm_forward(lm_model *m, int token, int pos, float *logits);
void lm_reset(lm_model *m);          /* forget KV state */

/* Prefill positions [0, n_tok) in one call: bit-identical KV cache and
 * (optional, last-token) logits to n_tok lm_forward calls from a reset
 * cache, with the weight matmuls batched through the kernel layer's
 * gemv_batch_rows entry (AMX tiles where available).
 * C CORE ONLY today (LM_IMPL=c): the Rust core's port is owed. */
void lm_prefill(lm_model *m, const int *tokens, int n_tok, float *logits);

/* ------------------------------------------------------------- run */

typedef void (*lm_emit)(const char *piece, void *ud);

/* Mean nll over non-overlapping context windows of an int32 token file.
 * Honours FC_EVAL_SHARD="i/N" so the eval parallelises across processes. */
int lm_eval(lm_model *m, const char *ids_path, lm_emit emit, void *ud);

/* Greedy generation from a whitespace-separated token-id prompt. */
int lm_generate(lm_model *m, const char *prompt, long max_tokens,
                lm_emit emit, void *ud);

/* Same graph, two datapaths, logits compared bitwise. The engine-level
 * statement of the kernel layer's contract. Returns the number of
 * differing logits (0 = pass), or negative on error. */
long lm_kernel_parity(lm_model *m, const char *other_kernel, int ntok,
                      lm_emit emit, void *ud);

/* Prefill parity + timing: lm_prefill vs the lm_forward loop, logits
 * and written-KV compared bitwise; a speed line prints only after
 * parity passes. Returns 0 on pass. */
int lm_prefill_bench(lm_model *m, int ntok, lm_emit emit, void *ud);

/* Run tokens 0,1,..,ntok-1 (mod vocab) and write every position's logits
 * as raw float32 to `path`. This is the hook the INDEPENDENT reference
 * hangs off (tools/ptq/ref_forward.py): kernel parity compares the engine
 * to itself and so cannot see a wrong muP scalar, a mis-transcribed MoE
 * gating order, or an off-by-one attention mask. A second implementation
 * can. Token choice is fixed rather than random so both sides agree
 * without exchanging anything but the container. */
int lm_dump_logits(lm_model *m, int ntok, const char *path, lm_emit emit,
                   void *ud);

/* Environment integer with a legacy alias, so renaming a knob does not
 * break a job script mid-flight. */
int lm_env_i(const char *key, const char *legacy, int dflt);

/* ------------------------------------------------ attention declaration */

/* The EFFECTIVE attention treatment of the loaded model, assembled from
 * the attention variant(s) actually selected — never a constant an engine
 * asserts. Codes are fcs_attn_path values (runtime/codec/fcs_conformance.h):
 * 1 on-codebook, 5 fp32, ... `mf_covers_attn` is derived: all three axes
 * on the codebook AND the softmax not floating point (spec §8.4). `note`
 * is owned by the model and valid until lm_close. The C core's variant is
 * fp32 (its note names the coded implementation it declines); the Rust
 * core reports fp32 or the §8 coded variant (FC_ATTN=coded) per layer,
 * merged conservatively. */
typedef struct {
    int qk, av, kv;
    int softmax_fp;
    int mf_covers_attn;
    const char *note;
} lm_attn_decl;
void lm_attn_declaration(const lm_model *m, lm_attn_decl *out);

/* Render the effective declaration as one line for the fc_conformance
 * record ("QK x / AV y / KV z / softmax w; mf covers attention: YES|NO;
 * <note>"). Shared by the engines so the wording is assembled from the
 * declaration in one place, never retyped per engine. */
int lm_attn_render(const lm_model *m, char *dst, size_t cap);

#endif /* LM_H */

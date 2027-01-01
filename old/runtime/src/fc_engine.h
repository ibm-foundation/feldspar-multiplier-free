/* fc_engine.h — engine abstraction for feldspar-chat (design v0.1)
 * Two link-time implementations: engine_stub.c (default) and
 * engine_feldspar.c (compiled when FELDSPAR_SRC is provided to make).
 */
#ifndef FC_ENGINE_H
#define FC_ENGINE_H

#include <stddef.h>
#include <stdint.h>

typedef enum { FC_BACKEND_NEON = 0, FC_BACKEND_GPU = 1 } fc_backend;

typedef struct {
    uint64_t tokens;        /* tokens emitted in last completed generation */
    double   wall_ms;       /* decode-phase wall time (prefill excluded)   */
    double   prefill_ms;    /* prompt-processing wall time                 */
    double   gpu_busy_pct;  /* engine-reported GPU busy fraction, 0..100   */
} fc_stats;

/* Spec conformance (feldspar-codec-spec-v2 sec 11): every engine publishes how
 * it treats the codec, weights, activations, and -- explicitly -- attention,
 * so snapping and attention special-casing are never silent.
 * Conformance IS bit_exact: a conforming mode produces bit-exact outputs to
 * the same inputs, whatever its datapath (shift-add, integer multiply,
 * SDOT). multiplier_free is a declared property the codec enables, not a
 * requirement. Non-conforming modes (skeleton, b=k, fp epilogues) are
 * permitted but must be declared here, never a silent default. */
typedef struct {
    const char *codec_read;       /* "none" | "fsm-2" ...               */
    const char *strategy;         /* "bitops" | "dequant" | "decode"    */
    const char *strategy_version; /* "v1" ...                           */
    const char *weight_path;      /* "exact" | "snapped" | "dequant"    */
    const char *activation_path;  /* "exact" | "b=k" | "skeleton"       */
    const char *bit_exact;        /* "yes" | "no" | "partial", naming
                                     the verification or the departure  */
    const char *attn;             /* explicit attention treatment       */
    const char *multiplier_free;  /* "yes" | "no" | "partial"           */
    const char *residency;        /* spec v4.9 serve-time weight residency,
                                     assembled from the SELECTED kernel(s);
                                     "UNDECLARED" = uncitable by any
                                     footprint or speed claim            */
} fc_conformance;

typedef struct fc_engine fc_engine;

/* Called once per token piece, from the generation thread. */
typedef void (*fc_token_cb)(const char *piece, void *ud);

/* Open a .fs checkpoint. Returns NULL on failure with message in err. */
fc_engine  *fc_open(const char *fs_path, fc_backend b, char *err, size_t errlen);

/* Switch backend. Returns 0 on success, ENOSYS if the backend is not
 * available in this build (message in err). Weight blob is shared state;
 * no reload is performed. Caller must not be mid-generation. */
int         fc_set_backend(fc_engine *e, fc_backend b, char *err, size_t errlen);
fc_backend  fc_get_backend(const fc_engine *e);

/* Blocking; run on a worker thread. Streams pieces via on_tok.
 * Returns 0 on completion, 1 if cancelled, negative on error. */
int         fc_generate(fc_engine *e, const char *prompt,
                        fc_token_cb on_tok, void *ud);

/* Async-safe cancel of an in-flight fc_generate. */
void        fc_cancel(fc_engine *e);

fc_stats    fc_last_stats(const fc_engine *e);

/* Reset conversation state (history/KV) without reloading weights, so
 * benchmark turns are independent. No-op for stateless engines. */
void        fc_reset(fc_engine *e);

/* Instantaneous engine-reported GPU busy (0..100). On the Metal backend
 * this is derived from command-buffer completion handlers (public API),
 * i.e. it measures OUR occupancy, not system GPU load. Stub: synthetic. */
double      fc_gpu_busy_now(const fc_engine *e);

const char *fc_engine_name(const fc_engine *e);   /* e.g. "stub", "feldspar" */
const char *fc_model_name(const fc_engine *e);    /* e.g. "3B-MoE"       */
fc_conformance fc_get_conformance(const fc_engine *e);

void        fc_close(fc_engine *e);

#endif /* FC_ENGINE_H */

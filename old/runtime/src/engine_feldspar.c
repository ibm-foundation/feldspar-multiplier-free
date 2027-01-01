/* engine_feldspar.c — thin shim over feldspar.c (design v0.1).
 * Compiled only when FELDSPAR_SRC is passed to make. Links and runs as-is,
 * but returns a clear "shim not mapped" error until the three hook points
 * below are connected to the entry points in your feldspar.c / .fs loader.
 * GPU backend returns ENOSYS until a Metal kernel exists — the toggle is
 * wired in the UI so it lights up the day the backend does.
 *
 * MAPPING (edit these, then build with -DFC_FELDSPAR_MAPPED):
 *   1. fs_hook_load(path)          -> your .fs loader returning model handle
 *   2. fs_hook_decode(h, prompt,   -> your streaming decode loop; call
 *                     emit, ud,       emit(piece, ud) per token piece and
 *                     cancel_flag)    poll *cancel_flag between tokens
 *   3. fs_hook_free(h)             -> teardown
 */
#define _POSIX_C_SOURCE 200809L
#include "fc_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

#ifdef FC_FELDSPAR_MAPPED
/* Declare your feldspar.c entry points here and implement the three hooks. */
extern void *fs_hook_load(const char *path);
extern int   fs_hook_decode(void *h, const char *prompt,
                            void (*emit)(const char *, void *), void *ud,
                            volatile int *cancel_flag);
extern void  fs_hook_free(void *h);
/* optional: candidates override to report their true shapes; the weak
 * default kept harness CSVs claiming "3B-MoE" for every candidate,
 * which mislabeled the pythia-70m-shaped runs */
__attribute__((weak)) const char *fs_hook_name(void) { return NULL; }
__attribute__((weak)) const fc_conformance *fs_hook_conformance(void) { return NULL; }
/* optional: clear per-conversation state (KV/positions) so bench runs
 * are independent; default no-op preserves prior behavior for
 * candidates that never implemented it. */
__attribute__((weak)) void fs_hook_reset(void *model) { (void)model; }
#endif

struct fc_engine {
    fc_backend backend;
    volatile int cancel;
    fc_stats last;
    void *model;                 /* feldspar model handle */
    char model_name[64];
    const fc_conformance *conf;
};

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

fc_engine *fc_open(const char *fs_path, fc_backend b, char *err, size_t errlen) {
    if (b == FC_BACKEND_GPU) {
        if (err) snprintf(err, errlen, "GPU backend not implemented (ENOSYS)");
        return NULL;
    }
#ifndef FC_FELDSPAR_MAPPED
    (void)fs_path;
    if (err) snprintf(err, errlen,
        "feldspar shim not mapped: edit engine_feldspar.c hooks, "
        "build with -DFC_FELDSPAR_MAPPED");
    return NULL;
#else
    fc_engine *e = calloc(1, sizeof *e);
    if (!e) { if (err) snprintf(err, errlen, "out of memory"); return NULL; }
    e->backend = b;
    e->model = fs_hook_load(fs_path);
    if (!e->model) {
        if (err) snprintf(err, errlen, "failed to load %s", fs_path);
        free(e);
        return NULL;
    }
    { const char *hn = fs_hook_name();
      snprintf(e->model_name, sizeof e->model_name, "%s",
               hn ? hn : (fs_path ? fs_path : "3B-MoE (feldspar)")); }
    e->conf = fs_hook_conformance();
    return e;
#endif
}

int fc_set_backend(fc_engine *e, fc_backend b, char *err, size_t errlen) {
    if (b == FC_BACKEND_GPU) {
        if (err) snprintf(err, errlen,
            "GPU (Metal) backend not implemented yet — staying on NEON");
        return ENOSYS;
    }
    e->backend = b;
    return 0;
}

fc_backend fc_get_backend(const fc_engine *e) { return e->backend; }

fc_conformance fc_get_conformance(const fc_engine *e) {
    if (e && e->conf) return *e->conf;
    /* A candidate without fs_hook_conformance gets no capability claims:
     * spec sec 11.2 says undeclared paths may not be presented as conformant,
     * so multiplier_free defaults to "no" until the candidate declares. */
    fc_conformance d = {"none","feldspar","undeclared","undeclared","undeclared",
        "no (undeclared)",
        "UNDECLARED — candidate must provide fs_hook_conformance (spec sec 11.3)",
        "no (undeclared)"};
    return d;
}

/* count emissions on the way through so fc_stats.tokens is truthful
 * for the bench harness regardless of candidate behavior */
typedef struct { fc_token_cb cb; void *ud; uint64_t n; } counted_cb;
static void count_tramp(const char *piece, void *ud) {
    counted_cb *c = ud;
    c->n++;
    c->cb(piece, c->ud);
}

int fc_generate(fc_engine *e, const char *prompt, fc_token_cb on_tok, void *ud) {
#ifndef FC_FELDSPAR_MAPPED
    (void)prompt; (void)on_tok; (void)ud;
    return -ENOSYS;
#else
    e->cancel = 0;
    double t0 = now_ms();
    counted_cb cc = { on_tok, ud, 0 };
    int rc = fs_hook_decode(e->model, prompt, count_tramp, &cc, &e->cancel);
    e->last.tokens = cc.n;
    e->last.wall_ms = now_ms() - t0;
    e->last.prefill_ms = 0.0;   /* split decode/prefill when the kernel reports it */
    /* tokens counted UI-side; engine may overwrite here if it counts too */
    e->last.gpu_busy_pct = 0.0;
    return e->cancel ? 1 : rc;
#endif
}

void fc_cancel(fc_engine *e) { e->cancel = 1; }

void fc_reset(fc_engine *e) { if (e && e->model) fs_hook_reset(e->model); }
fc_stats fc_last_stats(const fc_engine *e) { return e->last; }

double fc_gpu_busy_now(const fc_engine *e) {
    (void)e;
    /* Metal backend: report busy-time between command-buffer completion
     * handlers here (public API; measures our occupancy). Until then: 0,
     * which is truthful. */
    return 0.0;
}

const char *fc_engine_name(const fc_engine *e) { (void)e; return "feldspar"; }
const char *fc_model_name(const fc_engine *e) {
    return e->model_name[0] ? e->model_name : "3B-MoE";
}

void fc_close(fc_engine *e) {
#ifdef FC_FELDSPAR_MAPPED
    if (e->model) fs_hook_free(e->model);
#endif
    free(e);
}

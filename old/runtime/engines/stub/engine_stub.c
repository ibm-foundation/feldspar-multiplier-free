/* engine_stub.c — default engine for feldspar-chat (design v0.1).
 * Emits canned token streams at configurable rates (defaults per the
 * forecast table: 800 tok/s NEON, 1200 tok/s GPU) and burns a calibrated
 * busy-loop so the CPU sparkline shows realistic load. No checkpoint or
 * kernel dependency. Rates: env FC_STUB_TOKPS_NEON / FC_STUB_TOKPS_GPU.
 */
#define _POSIX_C_SOURCE 200809L
#include "fc_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

struct fc_engine {
    fc_backend backend;
    volatile int cancel;
    volatile int generating;
    double gen_end_ms;
    fc_stats last;
    unsigned rng;
    int reply_ix;
    char model[32];
    double tokps[2];      /* [NEON, GPU] */
    double busy_frac[2];  /* CPU busy fraction of token interval */
};

static const char *k_replies[] = {
    "The 24-cell is the unique self-dual regular 4-polytope with no "
    "3-dimensional analogue; its 24 vertices form the F4 root system and, "
    "read as quaternions, the units of the Hurwitz order. That double life "
    "— optimal lattice packing in R4 and a finite group under quaternion "
    "multiplication — is exactly what the codebook exploits: snapping is a "
    "lattice operation, while composition of labels is group arithmetic, "
    "so the angle path of an inner product reduces to Boolean index "
    "algebra with no multiplies at all.",

    "Decode throughput on this machine is governed by two ceilings. The "
    "memory ceiling is bandwidth divided by active weight traffic per "
    "token, and at 1.4 bits per weight the traffic term is small enough "
    "that a fanless laptop clears interactive rates comfortably. The "
    "compute ceiling is the Boolean issue rate of the vector pipes; with "
    "EOR3 carrying three-way XOR in one instruction, a carry-save full "
    "adder costs three NEON ops, which recovers most of the ternary-LUT "
    "factor that vpternlog provides on x86. The interesting property is "
    "that both ceilings sit within about ten percent of each other on "
    "every Apple silicon generation since M1.",

    "Sub-bit rates come from structure rather than smaller scalars: the "
    "trellis walks a finite-state machine over weight rows so that the "
    "effective codebook per step is a coset of the 24-cell, and Viterbi "
    "encoding amortizes the choice across the row. The sigma-delta path "
    "already in the kernel is the one-state greedy special case, which is "
    "why the trellis slots in without disturbing exactness: reconstruction "
    "still lands on Hurwitz integers, and position computability survives "
    "segmentation.",
};
enum { K_NREPLIES = sizeof k_replies / sizeof k_replies[0] };

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static double env_rate(const char *name, double dflt) {
    const char *s = getenv(name);
    if (!s || !*s) return dflt;
    double v = atof(s);
    return v > 0 ? v : dflt;
}

fc_engine *fc_open(const char *fs_path, fc_backend b, char *err, size_t errlen) {
    (void)fs_path; /* stub accepts any path, including none */
    fc_engine *e = calloc(1, sizeof *e);
    if (!e) { if (err) snprintf(err, errlen, "out of memory"); return NULL; }
    e->backend = b;
    e->rng = 0x24CE11u;
    snprintf(e->model, sizeof e->model, "3B-MoE (stub)");
    e->tokps[FC_BACKEND_NEON] = env_rate("FC_STUB_TOKPS_NEON", 800.0);
    e->tokps[FC_BACKEND_GPU]  = env_rate("FC_STUB_TOKPS_GPU", 1200.0);
    e->busy_frac[FC_BACKEND_NEON] = 0.85;  /* NEON path: CPU does the work  */
    e->busy_frac[FC_BACKEND_GPU]  = 0.12;  /* GPU path: CPU mostly submits  */
    return e;
}

int fc_set_backend(fc_engine *e, fc_backend b, char *err, size_t errlen) {
    (void)err; (void)errlen;
    e->backend = b;   /* stub supports both; feldspar shim returns ENOSYS for GPU */
    return 0;
}

fc_conformance fc_get_conformance(const fc_engine *e) {
    (void)e;
    fc_conformance d = {"none","stub","-","-","-","n/a (no model)",
                        "canned tokens (no model)","n/a"};
    return d;
}

fc_backend fc_get_backend(const fc_engine *e) { return e->backend; }

int fc_generate(fc_engine *e, const char *prompt, fc_token_cb on_tok, void *ud) {
    (void)prompt;
    e->cancel = 0;
    e->generating = 1;
    const char *reply = k_replies[e->reply_ix++ % K_NREPLIES];
    const double interval_ms = 1e3 / e->tokps[e->backend];
    const double busy = e->busy_frac[e->backend];

    double t0 = now_ms();
    uint64_t ntok = 0;
    const char *p = reply;
    char piece[64];

    while (*p && !e->cancel) {
        /* next whitespace-delimited piece, trailing space kept */
        size_t n = 0;
        while (p[n] && p[n] != ' ' && n < sizeof piece - 2) n++;
        while (p[n] == ' ' && n < sizeof piece - 2) n++;
        memcpy(piece, p, n); piece[n] = 0; p += n;

        /* pace: busy-burn `busy` fraction of the interval, sleep the rest */
        double t_start = now_ms();
        volatile unsigned sink = e->rng;
        while (now_ms() - t_start < interval_ms * busy)
            sink = sink * 1664525u + 1013904223u;
        e->rng = sink;
        double remain = interval_ms - (now_ms() - t_start);
        if (remain > 0.05) {
            struct timespec ts = { 0, (long)(remain * 1e6) };
            nanosleep(&ts, NULL);
        }
        on_tok(piece, ud);
        ntok++;
    }

    e->last.tokens = ntok;
    e->last.prefill_ms = 0.0;
    e->last.wall_ms = now_ms() - t0;
    e->last.gpu_busy_pct = (e->backend == FC_BACKEND_GPU) ? 65.0 : 0.0;
    e->gen_end_ms = now_ms();
    e->generating = 0;
    return e->cancel ? 1 : 0;
}

void fc_cancel(fc_engine *e) { e->cancel = 1; }

void fc_reset(fc_engine *e) { e->reply_ix = 0; }

fc_stats fc_last_stats(const fc_engine *e) { return e->last; }

double fc_gpu_busy_now(const fc_engine *e) {
    /* Real occupancy counters on the Metal backend will be smoothed over
     * command-buffer completion handlers; mirror that with a ~1.5 s decay
     * so short generations remain visible at the 500 ms sampling rate. */
    if (e->backend != FC_BACKEND_GPU) return 0.0;
    if (e->generating) {
        unsigned r = e->rng ^ 0x9E3779B9u;
        return 58.0 + (double)(r % 1400) / 100.0;
    }
    if (e->gen_end_ms > 0) {
        double dt = now_ms() - e->gen_end_ms;
        if (dt < 1500.0) return 65.0 * (1.0 - dt / 1500.0);
    }
    return 0.0;
}

const char *fc_engine_name(const fc_engine *e) { (void)e; return "stub"; }
const char *fc_model_name(const fc_engine *e)  { return e->model; }

void fc_close(fc_engine *e) { free(e); }

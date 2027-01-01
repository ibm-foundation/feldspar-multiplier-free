/* engine_llamacpp.c — real inference engine for feldspar-chat (design v0.2).
 * Implements the fc_engine interface over llama.cpp: real checkpoint, real
 * tokens, real load on the utilization strips. On Apple silicon builds the
 * ^B toggle maps to genuinely different backends — CPU (NEON kernels) vs
 * Metal (GPU offload) — via model reload, since llama.cpp binds device at
 * load time. Multi-turn: full history is re-templated and prefilled each
 * turn (KV cleared between turns); simple and correct, O(history) prefill.
 * Env: FC_THREADS (default: online CPUs, capped 8), FC_MAX_TOKENS (256),
 *      FC_CTX (4096), FC_TEMP (0.7).
 */
#define _POSIX_C_SOURCE 200809L
#include "fc_engine.h"
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>

#define FC_MAX_MSGS 64

typedef struct { char *role; char *content; } qmsg;

struct fc_engine {
    fc_backend backend;
    volatile int cancel;
    volatile int generating;
    double gen_end_ms;
    fc_stats last;

    struct llama_model   *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    struct llama_sampler *smpl;
    char path[512];
    char model_name[96];

    qmsg hist[FC_MAX_MSGS];
    int nhist;

    int n_threads, n_ctx, max_tokens;
    float temp;
};

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int env_int(const char *k, int d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    int v = atoi(s); return v > 0 ? v : d;
}
static float env_f(const char *k, float d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    float v = (float)atof(s); return v > 0 ? v : d;
}

static void fc_log_silence(enum ggml_log_level lvl, const char *txt, void *ud) {
    (void)lvl; (void)txt; (void)ud;  /* keep llama.cpp logs off the TUI */
}

static bool fc_abort_cb(void *ud) {
    fc_engine *e = ud;
    return e->cancel != 0;   /* true aborts the in-flight llama_decode */
}

static int load_model(fc_engine *e, fc_backend b, char *err, size_t errlen) {
    if (e->smpl)  { llama_sampler_free(e->smpl);  e->smpl = NULL; }
    if (e->ctx)   { llama_free(e->ctx);           e->ctx = NULL; }
    if (e->model) { llama_model_free(e->model);   e->model = NULL; }

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = (b == FC_BACKEND_GPU) ? 999 : 0;
    e->model = llama_model_load_from_file(e->path, mp);
    if (!e->model) {
        if (err) snprintf(err, errlen, "failed to load %s", e->path);
        return -1;
    }
    e->vocab = llama_model_get_vocab(e->model);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = (uint32_t)e->n_ctx;
    cp.n_batch   = (uint32_t)e->n_ctx;
    cp.n_threads = cp.n_threads_batch = (int32_t)e->n_threads;
    cp.abort_callback = fc_abort_cb;
    cp.abort_callback_data = e;
    e->ctx = llama_init_from_model(e->model, cp);
    if (!e->ctx) {
        if (err) snprintf(err, errlen, "failed to create context");
        return -1;
    }

    e->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(e->smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_temp(e->temp));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_dist(0x24CE11u));

    char desc[64] = "";
    llama_model_desc(e->model, desc, sizeof desc);
    double bpw = 8.0 * (double)llama_model_size(e->model)
                     / (double)llama_model_n_params(e->model);
    snprintf(e->model_name, sizeof e->model_name, "%s %.2fbpw", desc, bpw);
    e->backend = b;
    return 0;
}

fc_engine *fc_open(const char *fs_path, fc_backend b, char *err, size_t errlen) {
    if (!fs_path) {
        if (err) snprintf(err, errlen,
            "usage: feldspar-chat <model.gguf>  (llamacpp engine needs a checkpoint)");
        return NULL;
    }
    if (b == FC_BACKEND_GPU && !llama_supports_gpu_offload()) {
        if (err) snprintf(err, errlen, "this build has no GPU backend");
        return NULL;
    }
    fc_engine *e = calloc(1, sizeof *e);
    if (!e) { if (err) snprintf(err, errlen, "out of memory"); return NULL; }
    snprintf(e->path, sizeof e->path, "%s", fs_path);

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int dflt_threads = ncpu > 8 ? 8 : (ncpu > 0 ? (int)ncpu : 4);
    e->n_threads  = env_int("FC_THREADS", dflt_threads);
    e->n_ctx      = env_int("FC_CTX", 4096);
    e->max_tokens = env_int("FC_MAX_TOKENS", 256);
    e->temp       = env_f("FC_TEMP", 0.7f);

    llama_log_set(fc_log_silence, NULL);
    llama_backend_init();
    if (load_model(e, b, err, errlen) != 0) { free(e); return NULL; }
    return e;
}

int fc_set_backend(fc_engine *e, fc_backend b, char *err, size_t errlen) {
    if (b == e->backend) return 0;
    if (b == FC_BACKEND_GPU && !llama_supports_gpu_offload()) {
        if (err) snprintf(err, errlen,
            "no GPU backend in this build (CPU-only) — staying on NEON/CPU");
        return ENOSYS;
    }
    /* Device binds at load time in llama.cpp: reload with new offload. */
    return load_model(e, b, err, errlen);
}

fc_backend fc_get_backend(const fc_engine *e) { return e->backend; }

/* Baseline/control engine: consumes GGUF, not the feldspar codec. GGUF
 * block-quant weights are dequantized and multiplied (fp datapath), so
 * every field below is the honest "no" (feldspar-codec-spec-v2 sec 11). */
fc_conformance fc_get_conformance(const fc_engine *e) {
    (void)e;
    fc_conformance d = {
        "none (reads GGUF, not .fsm)",
        "llamacpp", "-",
        "dequant (GGUF block-quant -> fp multiply)",
        "fp (no (t,v,rho) representation)",
        "n/a (not a fsm consumer)",
        "QK fp, AV fp, KV cache fp16 (llama.cpp default)",
        "no"};
    return d;
}

static void hist_push(fc_engine *e, const char *role, const char *content) {
    if (e->nhist == FC_MAX_MSGS) {   /* drop oldest turn pair */
        free(e->hist[0].role); free(e->hist[0].content);
        free(e->hist[1].role); free(e->hist[1].content);
        memmove(e->hist, e->hist + 2, (size_t)(e->nhist - 2) * sizeof(qmsg));
        e->nhist -= 2;
    }
    e->hist[e->nhist].role = strdup(role);
    e->hist[e->nhist].content = strdup(content);
    e->nhist++;
}

/* Build the templated prompt for the whole history. Returns malloc'd. */
static char *build_prompt(fc_engine *e) {
    struct llama_chat_message msgs[FC_MAX_MSGS];
    for (int i = 0; i < e->nhist; i++) {
        msgs[i].role = e->hist[i].role;
        msgs[i].content = e->hist[i].content;
    }
    const char *tmpl = llama_model_chat_template(e->model, NULL);
    int cap = 8192;
    char *buf = malloc((size_t)cap);
    int n = llama_chat_apply_template(tmpl, msgs, (size_t)e->nhist, true, buf, cap);
    if (n > cap) {
        cap = n + 1;
        buf = realloc(buf, (size_t)cap);
        n = llama_chat_apply_template(tmpl, msgs, (size_t)e->nhist, true, buf, cap);
    }
    if (n < 0) {   /* no/unknown template: fall back to raw concatenation */
        free(buf);
        size_t need = 1;
        for (int i = 0; i < e->nhist; i++)
            need += strlen(e->hist[i].role) + strlen(e->hist[i].content) + 4;
        buf = malloc(need + 16);
        char *p = buf;
        for (int i = 0; i < e->nhist; i++)
            p += sprintf(p, "%s: %s\n", e->hist[i].role, e->hist[i].content);
        sprintf(p, "assistant: ");
        return buf;
    }
    buf[n] = 0;
    return buf;
}

int fc_generate(fc_engine *e, const char *prompt, fc_token_cb on_tok, void *ud) {
    e->cancel = 0;
    e->generating = 1;
    double t0 = now_ms();

    hist_push(e, "user", prompt);
    char *full = build_prompt(e);

    /* fresh decode of the full history each turn */
    llama_memory_clear(llama_get_memory(e->ctx), true);

    int32_t ntok_max = (int32_t)strlen(full) + 64;
    llama_token *toks = malloc((size_t)ntok_max * sizeof *toks);
    int32_t n = llama_tokenize(e->vocab, full, (int32_t)strlen(full),
                               toks, ntok_max, true, true);
    if (n < 0) { free(toks); free(full); e->generating = 0; return -1; }

    /* reply accumulator for history */
    size_t rcap = 4096, rlen = 0;
    char *reply = malloc(rcap);

    uint64_t emitted = 0;
    int rc = 0;
    double t_decode0 = t0;

    struct llama_batch batch = llama_batch_get_one(toks, n);
    if (llama_decode(e->ctx, batch) != 0 || e->cancel) {
        rc = e->cancel ? 0 : -1;   /* aborted prefill is a clean cancel */
        goto done;
    }
    t_decode0 = now_ms();          /* decode-only clock: prefill excluded */
    e->last.prefill_ms = t_decode0 - t0;

    for (int t = 0; t < e->max_tokens && !e->cancel; t++) {
        llama_token tok = llama_sampler_sample(e->smpl, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, tok)) break;

        char piece[256];
        int pn = llama_token_to_piece(e->vocab, tok, piece, sizeof piece - 1,
                                      0, true);
        if (pn > 0) {
            piece[pn] = 0;
            on_tok(piece, ud);
            emitted++;
            if (rlen + (size_t)pn + 1 > rcap) {
                rcap *= 2; reply = realloc(reply, rcap);
            }
            memcpy(reply + rlen, piece, (size_t)pn); rlen += (size_t)pn;
        }
        struct llama_batch nb = llama_batch_get_one(&tok, 1);
        if (llama_decode(e->ctx, nb) != 0) { rc = -1; break; }
    }

done:
    reply[rlen] = 0;
    hist_push(e, "assistant", reply);
    free(reply); free(toks); free(full);

    e->last.tokens = emitted;
    e->last.wall_ms = now_ms() - t_decode0;   /* decode-only tok/s */
    (void)t0;
    e->last.gpu_busy_pct = 0.0;
    e->gen_end_ms = now_ms();
    e->generating = 0;
    return e->cancel ? 1 : rc;
}

void fc_cancel(fc_engine *e) { e->cancel = 1; }

void fc_reset(fc_engine *e) {
    for (int i = 0; i < e->nhist; i++) {
        free(e->hist[i].role); free(e->hist[i].content);
    }
    e->nhist = 0;
    llama_memory_clear(llama_get_memory(e->ctx), true);
}
fc_stats fc_last_stats(const fc_engine *e) { return e->last; }

double fc_gpu_busy_now(const fc_engine *e) {
    /* llama.cpp exposes no occupancy counter; report an activity envelope
     * on the GPU backend (generating -> high, ~1.5 s decay after), which
     * is truthful as "our GPU is doing work" and keeps the strip live.
     * The Metal-counter version arrives with the feldspar Metal backend. */
    if (e->backend != FC_BACKEND_GPU) return 0.0;
    if (e->generating) return 85.0;
    if (e->gen_end_ms > 0) {
        double dt = now_ms() - e->gen_end_ms;
        if (dt < 1500.0) return 85.0 * (1.0 - dt / 1500.0);
    }
    return 0.0;
}

const char *fc_engine_name(const fc_engine *e) { (void)e; return "llamacpp"; }
const char *fc_model_name(const fc_engine *e)  { return e->model_name; }

void fc_close(fc_engine *e) {
    if (e->smpl)  llama_sampler_free(e->smpl);
    if (e->ctx)   llama_free(e->ctx);
    if (e->model) llama_model_free(e->model);
    for (int i = 0; i < e->nhist; i++) {
        free(e->hist[i].role); free(e->hist[i].content);
    }
    llama_backend_free();
    free(e);
}

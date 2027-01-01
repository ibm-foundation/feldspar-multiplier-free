/* engines/neon-v1/fs_neon_v1.c
 * Full transformer decode over the bit-sliced NEON ternary kernel
 * (kernels/neon-bitsliced, csa_eor3 via runtime dispatch).
 *
 * Architecture (~0.67 GMAC/token, the 3B-MoE active-path budget):
 *   d_model 1536, 22 layers, 12 heads x 128, SwiGLU ffn 4096,
 *   vocab 32768 (ternary lm_head), RoPE, RMSNorm, fp32 KV cache.
 * Every matmul is a ternary bit-sliced GEMV: activations are absmax-
 * quantized to u8 (zero-point 128, corrected via precomputed row sums),
 * bit-sliced, and reduced by the CSA/CNT kernel; rows fan out across a
 * spin pool of FC_THREADS workers (default 4). Attention runs fp32 end to
 * end (uncoded, declared), heads split across the same pool.
 *
 * No trained .fs checkpoint exists yet, so weights are seeded-random
 * ternary (P(+1)=P(-1)=1/4) generated and packed at load: the compute,
 * memory traffic, cancellation, and streaming are all real; the language
 * is not. The .fs loader drops in here when the checkpoint lands.
 * Env: FC_THREADS (4), FC_CTX (1024, cap 4096), FC_MAX_TOKENS (256),
 *      FC_TEMP (0.7).
 */
#define _POSIX_C_SOURCE 200809L
#include "fk_gemv.h"
#include "fc_engine.h"
#include <stdatomic.h>
#include <pthread.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FS_D = 1536, FS_L = 22, FS_H = 12, FS_HD = 128, FS_FF = 4096,
       FS_VOCAB = 32768, FS_MAX_TH = 8, FS_MAX_PROMPT = 512 };

/* ---------------- deterministic rng ---------------- */
static uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* ---------------- ternary linear layer ---------------- */
typedef struct {
    fk_weights w;
    int32_t *rowsum;   /* sum_k w[r][k], for the zero-point correction */
    float scale;       /* 1/sqrt(K): mimics N(0,1/K) init magnitude */
} fs_lin;

/* P(+1)=P(-1)=1/4, P(0)=1/2 from two random words: one mix64 pair per
 * 64 weights, so 623M weights pack in well under a second. */
static int lin_build(fs_lin *ln, int n, int k, uint64_t seed) {
    size_t words = (size_t)k / 64, bytes = (size_t)n * words * 8;
    void *p = NULL, *q = NULL;
    if (posix_memalign(&p, 64, bytes)) return -1;
    if (posix_memalign(&q, 64, bytes)) { free(p); return -1; }
    ln->w.m = n; ln->w.k = k; ln->w.plus = p; ln->w.minus = q;
    ln->rowsum = malloc((size_t)n * sizeof *ln->rowsum);
    ln->scale = 1.0f / sqrtf((float)k);
    for (int r = 0; r < n; r++) {
        uint64_t s0 = mix64(seed ^ (uint64_t)r * 0xD1B54A32D192ED03ull);
        int32_t rs = 0;
        for (size_t wd = 0; wd < words; wd++) {
            uint64_t r1 = mix64(s0 ^ (wd * 2));
            uint64_t r2 = mix64(s0 ^ (wd * 2 + 1));
            uint64_t pw = r1 & ~r2, mw = r2 & ~r1;
            ln->w.plus [r * words + wd] = pw;
            ln->w.minus[r * words + wd] = mw;
            rs += __builtin_popcountll(pw) - __builtin_popcountll(mw);
        }
        ln->rowsum[r] = rs;
    }
    return 0;
}

static void lin_free(fs_lin *ln) {
    free(ln->w.plus); free(ln->w.minus); free(ln->rowsum);
}

/* ---------------- model ---------------- */
typedef struct {
    fs_lin wq, wk, wv, wo, w1, w2, w3;
    float *ln1, *ln2;                   /* rmsnorm gains, d each */
} fs_layer;

typedef struct fs_model fs_model;
typedef void (*fs_job)(fs_model *, int tid);

struct fs_model {
    int ctx, nth;
    fs_layer layer[FS_L];
    fs_lin head;
    float *lnf;
    float *freq;                        /* hd/2 RoPE frequencies */
    float *kc, *vc;                     /* [L][ctx][d], fp32 uncoded */
    fk_gemv_fn gemv;

    /* scratch (single generation thread) */
    float *x, *xn, *q, *kv_k, *kv_v, *att, *hb, *hb2, *tmp, *logits, *sc;
    uint8_t *xq;
    uint64_t *planes;
    int32_t *yi;

    /* spin pool */
    pthread_t th[FS_MAX_TH];
    int tids[FS_MAX_TH];
    _Atomic uint32_t jseq;
    _Atomic int jdone;
    volatile int jstop;
    fs_job jfn;
    fs_lin *j_lin;                      /* gemv job args */
    int j_layer, j_pos;                 /* attn job args */

    uint64_t rng;
    int pos;
};

/* ---------------- spin pool ---------------- */
static void *pool_worker(void *arg) {
    int tid = *(int *)arg;
    fs_model *M = (fs_model *)((char *)arg - tid * sizeof(int)
                               - offsetof(fs_model, tids));
    uint32_t last = 0;
    for (;;) {
        uint32_t s;
        while ((s = atomic_load_explicit(&M->jseq, memory_order_acquire)) == last)
            __asm__ volatile("yield");
        last = s;
        if (M->jstop) break;
        M->jfn(M, tid);
        atomic_fetch_add_explicit(&M->jdone, 1, memory_order_release);
    }
    return NULL;
}

static void run_job(fs_model *M, fs_job fn) {
    if (M->nth == 1) { fn(M, 0); return; }
    M->jfn = fn;
    atomic_store_explicit(&M->jdone, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
    fn(M, 0);
    while (atomic_load_explicit(&M->jdone, memory_order_acquire) < M->nth - 1)
        __asm__ volatile("yield");
}

/* ---------------- jobs ---------------- */
static void job_gemv(fs_model *M, int tid) {
    fs_lin *ln = M->j_lin;
    int N = ln->w.m;
    int r0 = (int)((long long)N * tid / M->nth);
    int r1 = (int)((long long)N * (tid + 1) / M->nth);
    if (r1 <= r0) return;
    size_t words = (size_t)ln->w.k / 64;
    fk_weights sub = { r1 - r0, ln->w.k,
                       ln->w.plus  + (size_t)r0 * words,
                       ln->w.minus + (size_t)r0 * words };
    M->gemv(&sub, M->planes, M->yi + r0);
}

static void job_attn(fs_model *M, int tid) {
    int l = M->j_layer, pos = M->j_pos;
    const float inv = 1.0f / sqrtf((float)FS_HD);
    for (int h = tid; h < FS_H; h += M->nth) {
        const float *qh = M->q + (size_t)h * FS_HD;
        const float *kbase = M->kc + ((size_t)l * M->ctx) * FS_D + (size_t)h * FS_HD;
        const float *vbase = M->vc + ((size_t)l * M->ctx) * FS_D + (size_t)h * FS_HD;
        float *sc = M->sc + (size_t)h * M->ctx;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float *kr = kbase + (size_t)t * FS_D;
            float acc = 0.f;
            for (int i = 0; i < FS_HD; i++) acc += qh[i] * kr[i];
            sc[t] = acc * inv;
            if (sc[t] > mx) mx = sc[t];
        }
        float sum = 0.f;
        for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
        float isum = 1.0f / sum;
        float *out = M->att + (size_t)h * FS_HD;
        memset(out, 0, FS_HD * sizeof *out);
        for (int t = 0; t <= pos; t++) {
            const float *vr = vbase + (size_t)t * FS_D;
            float p = sc[t] * isum;
            for (int i = 0; i < FS_HD; i++) out[i] += p * vr[i];
        }
    }
}

/* ---------------- fp helpers ---------------- */
static void rmsnorm(float *out, const float *x, const float *g, int n) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * g[i];
}

/* quantize (absmax, zp 128) -> slice -> pooled GEMV -> dequant */
static void lin_forward(fs_model *M, fs_lin *ln, const float *x, float *y) {
    int K = ln->w.k, N = ln->w.m;
    float amax = 0.f;
    for (int i = 0; i < K; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    if (amax == 0.f) { memset(y, 0, (size_t)N * sizeof *y); return; }
    float s = amax / 127.0f, is = 1.0f / s;
    for (int i = 0; i < K; i++) {
        int v = (int)lrintf(x[i] * is) + 128;
        M->xq[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
    fk_slice(M->xq, K, M->planes);
    M->j_lin = ln;
    run_job(M, job_gemv);
    float os = ln->scale * s;
    for (int i = 0; i < N; i++)
        y[i] = os * (float)(M->yi[i] - 128 * ln->rowsum[i]);
}

static void rope(fs_model *M, float *v, int pos) {   /* per head, half-split */
    for (int h = 0; h < FS_H; h++) {
        float *p = v + (size_t)h * FS_HD;
        for (int i = 0; i < FS_HD / 2; i++) {
            float th = (float)pos * M->freq[i];
            float c = cosf(th), s = sinf(th);
            float a = p[i], b = p[i + FS_HD / 2];
            p[i]            = a * c - b * s;
            p[i + FS_HD/2]  = a * s + b * c;
        }
    }
}

static void forward(fs_model *M, int id, int pos, int want_logits) {
    /* procedural ternary embedding: deterministic per (id, word) */
    uint64_t es = mix64(0xE3B0C44298FC1C14ull ^ (uint64_t)id);
    for (int j = 0; j < FS_D; j += 32) {
        uint64_t r1 = mix64(es ^ (uint64_t)(j * 2));
        uint64_t r2 = mix64(es ^ (uint64_t)(j * 2 + 1));
        for (int b = 0; b < 32; b++) {
            int plus = (r1 >> b) & 1, minus = ((r2 >> b) & 1) & !plus;
            M->x[j + b] = plus ? 1.0f : minus ? -1.0f : 0.0f;
        }
    }

    for (int l = 0; l < FS_L; l++) {
        fs_layer *ly = &M->layer[l];
        rmsnorm(M->xn, M->x, ly->ln1, FS_D);
        lin_forward(M, &ly->wq, M->xn, M->q);
        lin_forward(M, &ly->wk, M->xn, M->kv_k);
        lin_forward(M, &ly->wv, M->xn, M->kv_v);
        rope(M, M->q, pos);
        rope(M, M->kv_k, pos);
        float *kd = M->kc + ((size_t)l * M->ctx + pos) * FS_D;
        float *vd = M->vc + ((size_t)l * M->ctx + pos) * FS_D;
        for (int i = 0; i < FS_D; i++) { kd[i] = M->kv_k[i];
                                         vd[i] = M->kv_v[i]; }
        M->j_layer = l; M->j_pos = pos;
        run_job(M, job_attn);
        lin_forward(M, &ly->wo, M->att, M->tmp);
        for (int i = 0; i < FS_D; i++) M->x[i] += M->tmp[i];

        rmsnorm(M->xn, M->x, ly->ln2, FS_D);
        lin_forward(M, &ly->w1, M->xn, M->hb);
        lin_forward(M, &ly->w3, M->xn, M->hb2);
        for (int i = 0; i < FS_FF; i++) {
            float g = M->hb[i];
            M->hb[i] = (g / (1.0f + expf(-g))) * M->hb2[i];   /* SwiGLU */
        }
        lin_forward(M, &ly->w2, M->hb, M->tmp);
        for (int i = 0; i < FS_D; i++) M->x[i] += M->tmp[i];
    }
    if (want_logits) {
        rmsnorm(M->xn, M->x, M->lnf, FS_D);
        lin_forward(M, &M->head, M->xn, M->logits);
    }
}

/* ---------------- sampling + token text ---------------- */
static float env_f(const char *k, float d) {
    const char *s = getenv(k);
    if (!s || !*s) return d;
    float v = (float)atof(s);
    return v > 0 ? v : d;
}
static int env_i(const char *k, int d) {
    const char *s = getenv(k);
    if (!s || !*s) return d;
    int v = atoi(s);
    return v > 0 ? v : d;
}

static int sample(fs_model *M, float temp) {
    float mx = -1e30f;
    for (int i = 0; i < FS_VOCAB; i++) if (M->logits[i] > mx) mx = M->logits[i];
    double sum = 0.0;
    float it = 1.0f / (temp > 0.05f ? temp : 0.05f);
    for (int i = 0; i < FS_VOCAB; i++) {
        M->logits[i] = expf((M->logits[i] - mx) * it);
        sum += M->logits[i];
    }
    M->rng = mix64(M->rng);
    double u = (double)(M->rng >> 11) / 9007199254740992.0 * sum;
    double c = 0.0;
    for (int i = 0; i < FS_VOCAB; i++) {
        c += M->logits[i];
        if (c >= u) return i;
    }
    return FS_VOCAB - 1;
}

/* 15-bit id -> three consonant-vowel syllables + space ("kasetu ") */
static void detok(int id, char *out) {
    static const char cons[8] = {'k','s','t','n','h','m','r','l'};
    static const char vow[4]  = {'a','e','i','o'};
    int p = 0;
    for (int s = 2; s >= 0; s--) {
        int bits = (id >> (s * 5)) & 31;
        out[p++] = cons[bits >> 2];
        out[p++] = vow[bits & 3];
    }
    out[p++] = ' ';
    out[p] = 0;
}

static int tokenize(const char *prompt, int *ids, int max) {
    int n = 0;
    const char *p = prompt;
    while (*p && n < max) {
        while (*p == ' ' || *p == '\t' || *p == '\n') p++;
        if (!*p) break;
        uint32_t h = 2166136261u;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n') {
            h = (h ^ (uint8_t)*p) * 16777619u;
            p++;
        }
        ids[n++] = (int)(h % FS_VOCAB);
    }
    if (n == 0) ids[n++] = 1;
    return n;
}

/* ---------------- hooks (see ../../engine_feldspar.c) ---------------- */
const char *fs_hook_name(void) {
    return "673M-active ternary 2.0bpw (3B-MoE-class)";
}

void *fs_hook_load(const char *path) {
    (void)path;   /* .fs loader lands here; weights are synthesized for now */
    fs_model *M = calloc(1, sizeof *M);
    if (!M) return NULL;
    M->ctx = env_i("FC_CTX", 1024); if (M->ctx > 4096) M->ctx = 4096;
    if (M->ctx < 128) M->ctx = 128;
    M->nth = env_i("FC_THREADS", 4);
    if (M->nth < 1) M->nth = 1;
    if (M->nth > FS_MAX_TH) M->nth = FS_MAX_TH;
    M->rng = 0x24CE11u;

    int sha3 = fk_has_sha3();
    M->gemv = NULL;
    for (const fk_variant *v = fk_variants; v->name; v++) {
        if (v->needs_sha3 && !sha3) continue;
        if (!strcmp(v->name, sha3 ? "csa_eor3" : "csa")) M->gemv = v->fn;
    }
    if (!M->gemv) M->gemv = fk_gemv_ref;

    size_t nparam = 0;
    uint64_t seed = 0x51A2727Aull;
    for (int l = 0; l < FS_L; l++) {
        fs_layer *ly = &M->layer[l];
        lin_build(&ly->wq, FS_D, FS_D, seed ^ (uint64_t)(l * 16 + 1));
        lin_build(&ly->wk, FS_D, FS_D, seed ^ (uint64_t)(l * 16 + 2));
        lin_build(&ly->wv, FS_D, FS_D, seed ^ (uint64_t)(l * 16 + 3));
        lin_build(&ly->wo, FS_D, FS_D, seed ^ (uint64_t)(l * 16 + 4));
        lin_build(&ly->w1, FS_FF, FS_D, seed ^ (uint64_t)(l * 16 + 5));
        lin_build(&ly->w3, FS_FF, FS_D, seed ^ (uint64_t)(l * 16 + 6));
        lin_build(&ly->w2, FS_D, FS_FF, seed ^ (uint64_t)(l * 16 + 7));
        ly->ln1 = malloc(FS_D * sizeof(float));
        ly->ln2 = malloc(FS_D * sizeof(float));
        for (int i = 0; i < FS_D; i++) ly->ln1[i] = ly->ln2[i] = 1.0f;
        nparam += 4ull * FS_D * FS_D + 3ull * FS_D * FS_FF;
    }
    lin_build(&M->head, FS_VOCAB, FS_D, seed ^ 0xFFFF);
    nparam += (size_t)FS_VOCAB * FS_D;
    M->lnf = malloc(FS_D * sizeof(float));
    for (int i = 0; i < FS_D; i++) M->lnf[i] = 1.0f;
    M->freq = malloc((FS_HD / 2) * sizeof(float));
    for (int i = 0; i < FS_HD / 2; i++)
        M->freq[i] = powf(10000.0f, -2.0f * (float)i / (float)FS_HD);

    M->kc = calloc((size_t)FS_L * M->ctx * FS_D, sizeof(float));
    M->vc = calloc((size_t)FS_L * M->ctx * FS_D, sizeof(float));
    M->x  = malloc(FS_D * sizeof(float));
    M->xn = malloc(FS_D * sizeof(float));
    M->q  = malloc(FS_D * sizeof(float));
    M->kv_k = malloc(FS_D * sizeof(float));
    M->kv_v = malloc(FS_D * sizeof(float));
    M->att  = malloc(FS_D * sizeof(float));
    M->hb  = malloc(FS_FF * sizeof(float));
    M->hb2 = malloc(FS_FF * sizeof(float));
    M->tmp = malloc(FS_D * sizeof(float));
    M->logits = malloc(FS_VOCAB * sizeof(float));
    M->sc = malloc((size_t)FS_H * M->ctx * sizeof(float));
    M->xq = malloc(FS_FF);
    M->planes = malloc(8 * (FS_FF / 64) * sizeof(uint64_t));
    M->yi = malloc(FS_VOCAB * sizeof(int32_t));

    atomic_store(&M->jseq, 0);
    M->jstop = 0;
    for (int t = 1; t < M->nth; t++) {
        M->tids[t] = t;
        pthread_create(&M->th[t], NULL, pool_worker, &M->tids[t]);
    }

    fprintf(stderr, "neon-v1: %.0fM ternary params, ctx %d, %d threads, "
            "kernel %s\n", (double)nparam / 1e6, M->ctx, M->nth,
            sha3 ? "csa_eor3" : "csa");
    return M;
}

int fs_hook_decode(void *hm, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel_flag) {
    fs_model *M = hm;
    int ids[FS_MAX_PROMPT];
    int nid = tokenize(prompt, ids, FS_MAX_PROMPT);
    int max_tokens = env_i("FC_MAX_TOKENS", 256);
    float temp = env_f("FC_TEMP", 0.7f);

    M->pos = 0;   /* fresh sequence per call (shim passes latest turn) */
    for (int i = 0; i < nid - 1 && M->pos < M->ctx - 1; i++) {
        if (*cancel_flag) return 0;
        forward(M, ids[i], M->pos++, 0);
    }
    int id = ids[nid - 1];
    char piece[8];
    for (int t = 0; t < max_tokens && M->pos < M->ctx; t++) {
        if (*cancel_flag) break;
        forward(M, id, M->pos++, 1);
        id = sample(M, temp);
        detok(id, piece);
        emit(piece, ud);
    }
    return 0;
}

void fs_hook_free(void *hm) {
    fs_model *M = hm;
    if (!M) return;
    if (M->nth > 1) {
        M->jstop = 1;
        atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
        for (int t = 1; t < M->nth; t++) pthread_join(M->th[t], NULL);
    }
    for (int l = 0; l < FS_L; l++) {
        fs_layer *ly = &M->layer[l];
        lin_free(&ly->wq); lin_free(&ly->wk); lin_free(&ly->wv);
        lin_free(&ly->wo); lin_free(&ly->w1); lin_free(&ly->w2);
        lin_free(&ly->w3);
        free(ly->ln1); free(ly->ln2);
    }
    lin_free(&M->head);
    free(M->lnf); free(M->freq); free(M->kc); free(M->vc);
    free(M->x); free(M->xn); free(M->q); free(M->kv_k); free(M->kv_v);
    free(M->att); free(M->hb); free(M->hb2); free(M->tmp);
    free(M->logits); free(M->sc); free(M->xq); free(M->planes); free(M->yi);
    free(M);
}

const fc_conformance *fs_hook_conformance(void) {
    static const fc_conformance c = {
        "none (synthetic ternary weights; not the 24-cell codec)",
        "decode", "v1",
        "snapped (single ternary code per weight, no residual)",
        "int8 absmax per GEMV — LOSSY, outside the (t,v,rho) algebra",
        "n/a (not a fsm consumer; ternary perf vehicle, fp glue)",
        "QK fp32, AV fp32, KV cache fp32 (uncoded, declared; matches the "
        "torch-reference numerics — the former fp16 cache was an ad-hoc "
        "third numeric, removed)",
        "partial (weight GEMV Boolean CSA; attention, norms, RoPE, "
        "quant/dequant scaling are fp)"};
    return &c;
}

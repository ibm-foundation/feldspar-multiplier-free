/* engines/feldspar-dq/feldspar_dq.c
 * Dequant control for the feldspar format: the SAME seeded weight labels
 * feldspar-v1 runs (identical fs_mat_init seed and call order), but decoded
 * on the fly to numeric coordinates and MAC'd conventionally —
 * format-as-codec instead of format-as-execution-model.
 *
 * Kernel: 6-bit labels -> four TBL4 permutes against the 64x4 FS_ELT
 * coordinate tables -> vst4 interleave to chunk-major int8 weights in
 * {0,+-1,+-2} (doubled {0,+-1/2,+-1}) -> SDOT against int8 absmax-
 * quantized activations -> one dyadic row scale 2^(kw-1). Decode + MAC
 * verified at load against a scalar FS_ELT reference.
 *
 * Harness mirrors the feldspar block structurally (no norm layers, no
 * RoPE; per-tensor rms rescale plays the exponent-window role; fp32
 * softmax attention over 48 heads x 32, fp32 KV) but is NUMERIC: fp32
 * activations quantized per linear layer. What this surrenders vs
 * feldspar-v1: activation representation (back to quantize-per-layer),
 * the residual/rate dial, and multiplier-free execution. What it keeps:
 * the 1.5 bpw weight format.
 *
 * Two loaders, FS_DQ_PACKED (default 1):
 *   packed 1: labels stored 6-bit packed (4 labels / 3 bytes) — resident
 *             weights are truly 1.5 bpw; a base64-style TBL+shift unpack
 *             (12 bytes -> 16 labels) runs in front of the TBL4 decode.
 *             Byte labels and the unused bitplanes are freed after pack.
 *   packed 0: resident byte labels (2.0 bpw), no unpack stage.
 * Both self-checked against the scalar reference at load.
 * Env: FC_THREADS (4), FC_CTX (512), FC_MAX_TOKENS (256), FC_TEMP (0.7).
 * Shapes: pythia-70m default; FS_SHAPE=3b for the 3B-MoE-class config.
 */
#define _POSIX_C_SOURCE 200809L
#include "feldspar.h"
#include "fc_engine.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "feldspar_gen.h"   /* FS_ELT coordinate tables */

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifdef FV_SHAPE_3B
enum { FD_D = 1536, FD_DFF = 4096, FD_L = 22, FD_DH = 32,
       FD_NCH = FD_DH / 4, FD_NH = FD_D / FD_DH, FD_VOCAB = 32768,
       FD_MAX_PROMPT = 512 };
#else
enum { FD_D = 512, FD_DFF = 2048, FD_L = 6, FD_DH = 32,
       FD_NCH = FD_DH / 4, FD_NH = FD_D / FD_DH, FD_VOCAB = 32768,
       FD_MAX_PROMPT = 512 };
#endif

typedef struct fd_model_s fd_model;

struct fd_model_s {
    int ctx, nth, packed;
    fs_mat wq[FD_L], wk[FD_L], wv[FD_L], wo[FD_L], wup[FD_L], wdn[FD_L];
    fs_mat head;
    float nscale_d, nscale_ff;          /* 1/sqrt(K) init-style scales */
#if defined(__aarch64__)
    uint8x16x4_t T[4];                  /* TBL4 coord tables, one per coord */
#endif
    /* fp scratch */
    float *x, *q, *k, *v, *att, *hb, *logits, *sc;
    int8_t *xq;
    float *kc, *vc;                    /* [L][ctx][d] */
    /* spin pool */
    pthread_t th[8];
    struct fd_targ { fd_model *M; int tid; } targ[8];
    _Atomic uint32_t jseq;
    _Atomic int jdone;
    volatile int jstop;
    void (*jfn)(fd_model *, int);
    fs_mat *j_m; float *j_y; float j_s, j_ns; const int8_t *j_xq;
    int j_l, j_pos;
    uint64_t rng;
    int pos;
    double *prob;
};

static int env_i(const char *k, int d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    int v = atoi(s); return v > 0 ? v : d;
}
static float env_f(const char *k, float d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    float v = (float)atof(s); return v > 0 ? v : d;
}
static uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* ---- the dequant kernel: TBL4 label decode + SDOT ------------------- */
static int32_t row_dot_ref(const uint8_t *lab, int nc, const int8_t *xq) {
    int32_t acc = 0;
    for (int c = 0; c < nc; c++) {
        const int8_t *e = FS_ELT[lab[c] & 63];
        for (int i = 0; i < 4; i++)
            acc += (int32_t)e[i] * (int32_t)xq[4 * c + i];
    }
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static int32_t row_dot(const fd_model *M, const uint8_t *lab, int nc,
                       const int8_t *xq) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    int c = 0;
    int8_t wbuf[64] __attribute__((aligned(16)));
    for (; c + 16 <= nc; c += 16) {
        uint8x16_t L = vld1q_u8(lab + c);
        int8x16x4_t cv;
        cv.val[0] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[0], L));
        cv.val[1] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[1], L));
        cv.val[2] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[2], L));
        cv.val[3] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[3], L));
        vst4q_s8(wbuf, cv);              /* chunk-major decoded weights */
        const int8_t *xp = xq + 4 * c;
        a0 = vdotq_s32(a0, vld1q_s8(wbuf),      vld1q_s8(xp));
        a1 = vdotq_s32(a1, vld1q_s8(wbuf + 16), vld1q_s8(xp + 16));
        a2 = vdotq_s32(a2, vld1q_s8(wbuf + 32), vld1q_s8(xp + 32));
        a3 = vdotq_s32(a3, vld1q_s8(wbuf + 48), vld1q_s8(xp + 48));
    }
    int32_t acc = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    for (; c < nc; c++) {
        const int8_t *e = FS_ELT[lab[c] & 63];
        for (int i = 0; i < 4; i++)
            acc += (int32_t)e[i] * (int32_t)xq[4 * c + i];
    }
    return acc;
}
#else
static int32_t row_dot(const fd_model *M, const uint8_t *lab, int nc,
                       const int8_t *xq) {
    (void)M;
    return row_dot_ref(lab, nc, xq);
}
#endif

/* ---- 6-bit packed loader: 4 labels per 3 bytes, LSB-first ----------- */
static size_t pk_stride(int nc) { return (size_t)nc * 3 / 4; }

static void pack_labels(const uint8_t *lab, int n, uint8_t *out) {
    for (int g = 0; g < n / 4; g++) {
        uint32_t w = (uint32_t)lab[4*g] | ((uint32_t)lab[4*g+1] << 6)
                   | ((uint32_t)lab[4*g+2] << 12) | ((uint32_t)lab[4*g+3] << 18);
        out[3*g] = (uint8_t)w;
        out[3*g+1] = (uint8_t)(w >> 8);
        out[3*g+2] = (uint8_t)(w >> 16);
    }
}

static inline uint8_t unpack1(const uint8_t *p, int i) {
    int g = i >> 2, j = i & 3;
    uint32_t w = (uint32_t)p[3*g] | ((uint32_t)p[3*g+1] << 8)
               | ((uint32_t)p[3*g+2] << 16);
    return (uint8_t)((w >> (6 * j)) & 63);
}

static int32_t row_dot_packed_ref(const uint8_t *pk, int nc, const int8_t *xq) {
    int32_t acc = 0;
    for (int c = 0; c < nc; c++) {
        const int8_t *e = FS_ELT[unpack1(pk, c) & 63];
        for (int i = 0; i < 4; i++)
            acc += (int32_t)e[i] * (int32_t)xq[4 * c + i];
    }
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
/* 12 packed bytes -> 16 labels: TBL splays the three-byte groups into
 * u32 lanes (index 255 -> 0 pads the top byte), three shift/mask pairs
 * extract the sextets, SLI reassembles them byte-per-label. The load
 * reads 16 bytes for 12 used — packed buffers carry 4 pad bytes. */
static inline uint8x16_t unpack16(const uint8_t *p) {
    static const uint8_t IDX[16] = {0,1,2,255, 3,4,5,255, 6,7,8,255, 9,10,11,255};
    uint8x16_t raw = vqtbl1q_u8(vld1q_u8(p), vld1q_u8(IDX));
    uint32x4_t w = vreinterpretq_u32_u8(raw);
    uint32x4_t m6 = vdupq_n_u32(63);
    uint32x4_t o = vandq_u32(w, m6);
    o = vsliq_n_u32(o, vandq_u32(vshrq_n_u32(w, 6), m6), 8);
    o = vsliq_n_u32(o, vandq_u32(vshrq_n_u32(w, 12), m6), 16);
    o = vsliq_n_u32(o, vshrq_n_u32(w, 18), 24);
    return vreinterpretq_u8_u32(o);
}

static int32_t row_dot_packed(const fd_model *M, const uint8_t *pk, int nc,
                              const int8_t *xq) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    int c = 0;
    int8_t wbuf[64] __attribute__((aligned(16)));
    for (; c + 16 <= nc; c += 16) {
        uint8x16_t L = unpack16(pk + 3 * (c >> 2));
        int8x16x4_t cv;
        cv.val[0] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[0], L));
        cv.val[1] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[1], L));
        cv.val[2] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[2], L));
        cv.val[3] = vreinterpretq_s8_u8(vqtbl4q_u8(M->T[3], L));
        vst4q_s8(wbuf, cv);
        const int8_t *xp = xq + 4 * c;
        a0 = vdotq_s32(a0, vld1q_s8(wbuf),      vld1q_s8(xp));
        a1 = vdotq_s32(a1, vld1q_s8(wbuf + 16), vld1q_s8(xp + 16));
        a2 = vdotq_s32(a2, vld1q_s8(wbuf + 32), vld1q_s8(xp + 32));
        a3 = vdotq_s32(a3, vld1q_s8(wbuf + 48), vld1q_s8(xp + 48));
    }
    int32_t acc = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    for (; c < nc; c++) {
        const int8_t *e = FS_ELT[unpack1(pk, c) & 63];
        for (int i = 0; i < 4; i++)
            acc += (int32_t)e[i] * (int32_t)xq[4 * c + i];
    }
    return acc;
}
#else
static int32_t row_dot_packed(const fd_model *M, const uint8_t *pk, int nc,
                              const int8_t *xq) {
    (void)M;
    return row_dot_packed_ref(pk, nc, xq);
}
#endif

/* replace a matrix's byte labels with the 6-bit packed form (and drop
 * the bitplanes, which the dequant path never touches): resident weight
 * bytes fall to nc*3/4 per row = 1.5 bpw + 4 pad bytes per matrix */
static void mat_pack(fs_mat *m) {
    size_t st = pk_stride(m->nc);
    uint8_t *pk = malloc((size_t)m->rows * st + 4);
    for (int r = 0; r < m->rows; r++)
        pack_labels(m->wlab + (size_t)r * m->nc, m->nc, pk + (size_t)r * st);
    free(m->wlab);
    m->wlab = pk;
    free(m->wpl);
    m->wpl = NULL;
}

/* ---- spin pool ------------------------------------------------------- */
static void run_job(fd_model *M, void (*fn)(fd_model *, int)) {
    if (M->nth == 1) { fn(M, 0); return; }
    M->jfn = fn;
    atomic_store_explicit(&M->jdone, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
    fn(M, 0);
    while (atomic_load_explicit(&M->jdone, memory_order_acquire) < M->nth - 1)
        __asm__ volatile("yield");
}
static void *pool_worker(void *arg) {
    struct fd_targ *ta = arg;
    fd_model *M = ta->M;
    uint32_t last = 0;
    for (;;) {
        uint32_t sq;
        while ((sq = atomic_load_explicit(&M->jseq, memory_order_acquire)) == last)
            __asm__ volatile("yield");
        last = sq;
        if (M->jstop) break;
        M->jfn(M, ta->tid);
        atomic_fetch_add_explicit(&M->jdone, 1, memory_order_release);
    }
    return NULL;
}

static void job_gemv(fd_model *M, int tid) {
    fs_mat *m = M->j_m;
    int N = m->rows;
    int r0 = (int)((long long)N * tid / M->nth);
    int r1 = (int)((long long)N * (tid + 1) / M->nth);
    size_t stride = M->packed ? pk_stride(m->nc) : (size_t)m->nc;
    for (int r = r0; r < r1; r++) {
        const uint8_t *lab = m->wlab + (size_t)r * stride;
        int32_t acc = M->packed ? row_dot_packed(M, lab, m->nc, M->j_xq)
                                : row_dot(M, lab, m->nc, M->j_xq);
        /* doubled coords: value = acc/2 * 2^kw = acc * 2^(kw-1) */
        M->j_y[r] = (float)acc * M->j_s * M->j_ns
                  * ldexpf(1.0f, m->kw[r] - 1);
    }
}

/* quantize (absmax int8, signed — SDOT is signed x signed, no zero
 * point needed) -> pooled decode+SDOT rows -> fp dequant */
static void lin_forward(fd_model *M, fs_mat *m, const float *x, float *y,
                        float nscale) {
    int K = m->nc * 4, N = m->rows;
    float amax = 0.f;
    for (int i = 0; i < K; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    if (amax == 0.f) { memset(y, 0, (size_t)N * sizeof *y); return; }
    float s = amax / 127.0f, is = 1.0f / s;
    for (int i = 0; i < K; i++) {
        int v = (int)lrintf(x[i] * is);
        M->xq[i] = (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v);
    }
    M->j_m = m; M->j_y = y; M->j_xq = M->xq; M->j_s = s; M->j_ns = nscale;
    run_job(M, job_gemv);
}

/* per-tensor rms rescale — the numeric analog of the exponent-window
 * normalization the writeside applies in the coded path */
static void rms_rescale(float *x, int n) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= r;
}

static void job_attn(fd_model *M, int tid) {
    int l = M->j_l, pos = M->j_pos;
    const float inv = 1.0f / sqrtf((float)FD_DH);
    for (int h = tid; h < FD_NH; h += M->nth) {
        const float *qh = M->q + (size_t)h * FD_DH;
        const float *kb = M->kc + ((size_t)l * M->ctx) * FD_D + (size_t)h * FD_DH;
        const float *vb = M->vc + ((size_t)l * M->ctx) * FD_D + (size_t)h * FD_DH;
        float *sc = M->sc + (size_t)h * M->ctx;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float *kr = kb + (size_t)t * FD_D;
            float acc = 0.f;
            for (int i = 0; i < FD_DH; i++) acc += qh[i] * kr[i];
            sc[t] = acc * inv;
            if (sc[t] > mx) mx = sc[t];
        }
        float sum = 0.f;
        for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
        float isum = 1.0f / sum;
        float *out = M->att + (size_t)h * FD_DH;
        memset(out, 0, FD_DH * sizeof *out);
        for (int t = 0; t <= pos; t++) {
            const float *vr = vb + (size_t)t * FD_D;
            float p = sc[t] * isum;
            for (int i = 0; i < FD_DH; i++) out[i] += p * vr[i];
        }
    }
}

/* numeric decode of the same procedural coded embedding feldspar-v1 uses:
 * identical rng stream -> identical chunk labels/exponents -> the values
 * those codes represent */
static void embed(fd_model *M, int id) {
    uint64_t s = 0x24CE11ULL ^ ((uint64_t)id * 0x9E3779B97F4A7C15ULL);
    (void)mix64;
    for (int i = 0; i < FD_D / 4; i++) {
        uint8_t c;
        do { c = fs_rng(&s) & 63; } while ((c & 3) == 3);
        int te = (int)(fs_rng(&s) & 3);
        const int8_t *e = FS_ELT[c];
        for (int k2 = 0; k2 < 4; k2++)
            M->x[4 * i + k2] = 0.5f * (float)e[k2] * (float)(1 << te);
    }
    rms_rescale(M->x, FD_D);
}

static void forward(fd_model *M, int id, int pos, int want_logits) {
    embed(M, id);
    for (int l = 0; l < FD_L; l++) {
        lin_forward(M, &M->wq[l], M->x, M->q, M->nscale_d);
        rms_rescale(M->q, FD_D);
        lin_forward(M, &M->wk[l], M->x, M->k, M->nscale_d);
        rms_rescale(M->k, FD_D);
        lin_forward(M, &M->wv[l], M->x, M->v, M->nscale_d);
        float *kd = M->kc + ((size_t)l * M->ctx + pos) * FD_D;
        float *vd = M->vc + ((size_t)l * M->ctx + pos) * FD_D;
        for (int i = 0; i < FD_D; i++) { kd[i] = M->k[i];
                                         vd[i] = M->v[i]; }
        M->j_l = l; M->j_pos = pos;
        run_job(M, job_attn);
        rms_rescale(M->att, FD_D);
        lin_forward(M, &M->wo[l], M->att, M->x, M->nscale_d);
        rms_rescale(M->x, FD_D);
        lin_forward(M, &M->wup[l], M->x, M->hb, M->nscale_d);
        rms_rescale(M->hb, FD_DFF);
        lin_forward(M, &M->wdn[l], M->hb, M->x, M->nscale_ff);
        rms_rescale(M->x, FD_D);
    }
    if (want_logits)
        lin_forward(M, &M->head, M->x, M->logits, M->nscale_d);
    (void)pos;
}

/* ---- sampling + token text (as feldspar-v1) --------------------------- */
static int sample(fd_model *M, float temp) {
    double mu = 0, sd = 0;
    for (int i = 0; i < FD_VOCAB; i++) mu += (double)M->logits[i];
    mu /= FD_VOCAB;
    for (int i = 0; i < FD_VOCAB; i++) {
        double d = (double)M->logits[i] - mu; sd += d * d;
    }
    sd = sqrt(sd / FD_VOCAB); if (sd < 1e-9) sd = 1e-9;
    double it = 1.0 / (temp > 0.05f ? temp : 0.05f), sum = 0;
    for (int i = 0; i < FD_VOCAB; i++) {
        M->prob[i] = exp(((double)M->logits[i] - mu) / sd * it);
        sum += M->prob[i];
    }
    M->rng = mix64(M->rng);
    double u = (double)(M->rng >> 11) / 9007199254740992.0 * sum, c = 0;
    for (int i = 0; i < FD_VOCAB; i++) { c += M->prob[i]; if (c >= u) return i; }
    return FD_VOCAB - 1;
}

static void detok(int id, char *out) {
    static const char cons[8] = {'k','s','t','n','h','m','r','l'};
    static const char vow[4]  = {'a','e','i','o'};
    int p = 0;
    for (int s = 2; s >= 0; s--) {
        int bits = (id >> (s * 5)) & 31;
        out[p++] = cons[bits >> 2];
        out[p++] = vow[bits & 3];
    }
    out[p++] = ' '; out[p] = 0;
}

static int tokenize(const char *prompt, int *ids, int max) {
    int n = 0; const char *p = prompt;
    while (*p && n < max) {
        while (*p == ' ' || *p == '\t' || *p == '\n') p++;
        if (!*p) break;
        uint32_t h = 2166136261u;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n')
            h = (h ^ (uint8_t)*p++) * 16777619u;
        ids[n++] = (int)(h % FD_VOCAB);
    }
    if (n == 0) ids[n++] = 1;
    return n;
}

/* ---------------- hooks (see ../../engine_feldspar.c) ------------------ */
static int g_packed = 1;
const char *fs_hook_name(void) {
#ifdef FV_SHAPE_3B
    return g_packed ? "qz-3B-class 535M dq-SDOT packed 1.5bpw"
                    : "qz-3B-class 535M dq-SDOT bytes 2.0bpw";
#else
    return g_packed ? "qz-70m dq-SDOT packed 1.5bpw"
                    : "qz-70m dq-SDOT bytes 2.0bpw";
#endif
}

void *fs_hook_load(const char *path) {
    (void)path;
    fd_model *M = calloc(1, sizeof *M);
    if (!M) return NULL;
    M->ctx = env_i("FC_CTX", 512); if (M->ctx > 512) M->ctx = 512;
    if (M->ctx < 32) M->ctx = 32;
    M->nth = env_i("FC_THREADS", 4);
    if (M->nth < 1) M->nth = 1;
    if (M->nth > 8) M->nth = 8;
    M->packed = 1;
    { const char *e = getenv("FS_DQ_PACKED");
      if (e && *e && *e == '0') M->packed = 0; }
    g_packed = M->packed;
    M->rng = 0x24CE11ULL;
    M->nscale_d  = 1.0f / sqrtf((float)FD_D);
    M->nscale_ff = 1.0f / sqrtf((float)FD_DFF);

#if defined(__aarch64__)
    { uint8_t tb[4][64];
      for (int c = 0; c < 4; c++)
          for (int l = 0; l < 64; l++) tb[c][l] = (uint8_t)FS_ELT[l][c];
      for (int c = 0; c < 4; c++) memcpy(&M->T[c], tb[c], 64); }
#endif

    /* SAME seed and call order as feldspar-v1: identical weight tensors */
    uint64_t seed = 0x51A2727AULL;
    size_t nlab = 0;
    for (int l = 0; l < FD_L; l++) {
        fs_mat_init(&M->wq[l],  FD_D,   FD_D,   &seed);
        fs_mat_init(&M->wk[l],  FD_D,   FD_D,   &seed);
        fs_mat_init(&M->wv[l],  FD_D,   FD_D,   &seed);
        fs_mat_init(&M->wo[l],  FD_D,   FD_D,   &seed);
        fs_mat_init(&M->wup[l], FD_DFF, FD_D,   &seed);
        fs_mat_init(&M->wdn[l], FD_D,   FD_DFF, &seed);
        nlab += 4ull * FD_D * (FD_D / 4) + 2ull * FD_DFF * (FD_D / 4);
    }
    fs_mat_init(&M->head, FD_VOCAB, FD_D, &seed);
    nlab += (size_t)FD_VOCAB * (FD_D / 4);

    /* decode + SDOT self-check vs the scalar FS_ELT reference */
    {
        uint64_t s2 = 0xD0D0ULL;
        uint8_t lab[128]; int8_t xq[512];
        for (int i = 0; i < 128; i++) {
            uint8_t c;
            do { c = fs_rng(&s2) & 63; } while ((c & 3) == 3);
            lab[i] = c;
        }
        for (int i = 0; i < 512; i++) xq[i] = (int8_t)((int)(fs_rng(&s2) % 255) - 127);
        int32_t a = row_dot(M, lab, 128, xq), b = row_dot_ref(lab, 128, xq);
        if (a != b) {
            fprintf(stderr, "feldspar-dq: decode self-check FAILED (%d != %d)\n", a, b);
            free(M); return NULL;
        }
        uint8_t pk[96 + 4];
        pack_labels(lab, 128, pk);
        for (int i = 0; i < 128; i++)
            if (unpack1(pk, i) != lab[i]) {
                fprintf(stderr, "feldspar-dq: pack round-trip FAILED at %d\n", i);
                free(M); return NULL;
            }
        int32_t pa = row_dot_packed(M, pk, 128, xq);
        int32_t pb = row_dot_packed_ref(pk, 128, xq);
        if (pa != b || pb != b) {
            fprintf(stderr, "feldspar-dq: packed decode self-check FAILED (%d != %d)\n", pa, b);
            free(M); return NULL;
        }
    }

    if (M->packed) {
        for (int l = 0; l < FD_L; l++) {
            mat_pack(&M->wq[l]); mat_pack(&M->wk[l]); mat_pack(&M->wv[l]);
            mat_pack(&M->wo[l]); mat_pack(&M->wup[l]); mat_pack(&M->wdn[l]);
        }
        mat_pack(&M->head);
    }

    M->x = malloc(FD_D * sizeof(float));
    M->q = malloc(FD_D * sizeof(float));
    M->k = malloc(FD_D * sizeof(float));
    M->v = malloc(FD_D * sizeof(float));
    M->att = malloc(FD_D * sizeof(float));
    M->hb = malloc(FD_DFF * sizeof(float));
    M->logits = malloc(FD_VOCAB * sizeof(float));
    M->sc = malloc((size_t)FD_NH * M->ctx * sizeof(float));
    M->xq = malloc(FD_DFF);
    M->kc = calloc((size_t)FD_L * M->ctx * FD_D, sizeof(float));
    M->vc = calloc((size_t)FD_L * M->ctx * FD_D, sizeof(float));
    M->prob = malloc(sizeof(double) * FD_VOCAB);

    atomic_store(&M->jseq, 0);
    M->jstop = 0;
    for (int t = 1; t < M->nth; t++) {
        M->targ[t].M = M; M->targ[t].tid = t;
        pthread_create(&M->th[t], NULL, pool_worker, &M->targ[t]);
    }

    fprintf(stderr, "feldspar-dq: dequant control (TBL4+SDOT), %.1fM coded labels "
            "[%s], ctx %d, %d threads (decode self-checks passed)\n",
            (double)nlab / 1e6,
            M->packed ? "6-bit packed, 1.5bpw resident" : "byte labels, 2.0bpw",
            M->ctx, M->nth);
    return M;
}

int fs_hook_decode(void *hm, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel_flag) {
    fd_model *M = hm;
    int ids[FD_MAX_PROMPT];
    int nid = tokenize(prompt, ids, FD_MAX_PROMPT);
    int max_tokens = env_i("FC_MAX_TOKENS", 256);
    float temp = env_f("FC_TEMP", 0.7f);
    M->pos = 0;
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
    fd_model *M = hm;
    if (!M) return;
    if (M->nth > 1) {
        M->jstop = 1;
        atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
        for (int t = 1; t < M->nth; t++) pthread_join(M->th[t], NULL);
    }
    for (int l = 0; l < FD_L; l++) {
        fs_mat *ms[6] = {&M->wq[l],&M->wk[l],&M->wv[l],&M->wo[l],&M->wup[l],&M->wdn[l]};
        for (int i = 0; i < 6; i++) { free(ms[i]->wlab); free(ms[i]->kw); free(ms[i]->wpl); }
    }
    free(M->head.wlab); free(M->head.kw); free(M->head.wpl);
    free(M->x); free(M->q); free(M->k); free(M->v); free(M->att);
    free(M->hb); free(M->logits); free(M->sc); free(M->xq);
    free(M->kc); free(M->vc); free(M->prob);
    free(M);
}

const fc_conformance *fs_hook_conformance(void) {
    static const fc_conformance c = {
        "none (synthetic; dequant control, same labels as bitops-v1)",
        "dequant", "v1",
        "dequant (TBL decode labels->values, SDOT multiply; single-code, "
        "no residual)",
        "int8 absmax per GEMV — LOSSY, outside the (t,v,rho) algebra",
        "partial (integer decode+GEMV bit-exact vs scalar FS_ELT reference, "
        "self-checked at load; fp scale/rescale epilogue and int8 activation "
        "quant are off the exact ledger)",
        "QK fp32, AV fp32, KV cache fp32 (uncoded, declared; matches the "
        "torch-reference numerics — the former fp16 cache was an ad-hoc "
        "third numeric, removed)",
        "no (dequantize then integer multiply; fp attention and rescales)"};
    return &c;
}

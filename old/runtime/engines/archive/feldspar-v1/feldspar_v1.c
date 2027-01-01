/* engines/feldspar-v1/feldspar_v1.c
 * Decode on the Feldspar exact Boolean execution model (kernels/feldspar):
 * the B11 decode block composed into a token loop. Per layer:
 *
 *   acts --wq/wk/wv GEMV--> writeside-coded q,k; v cached in quarter units
 *        --per-head attention: scalar QK on skeleton triples, ROM-free
 *          dyadic softmax (weights are powers of two => exp2 IS a shift),
 *          shift-add AV with zero-weight skip
 *        --wo GEMV--> writeside --w_up--> writeside --w_down--> writeside
 *
 * Everything between embedding and the sampling head is exact integer/
 * Boolean work on the format: label-multiply plane circuit, exponent-bucket
 * popcount accumulation, Hurwitz write-side factorization, dyadic exponent
 * ledger (per-tensor ebase; cross-token drift reconciled by shifts, clamped
 * at the same W=8 window the design already imposes). Floats appear only in
 * the softmax-sampling boundary at the very top, which is outside the model.
 *
 * DEFAULT OPERATING POINT: LOSSLESS. Activations are represented, not
 * quantized — writeside carries the exact odd-norm residual rho through
 * every layer (it never compounds: each writeside re-factorizes fresh from
 * the row sums), and attention QK runs the two-path form exactly:
 * Re(rho_q_bar * (v_q_bar v_k) * rho_k), angle path on labels, residual
 * pairing in exact Hurwitz arithmetic. The skeleton (rho=1) path is the
 * special case and remains available as FS_SKELETON=1 for the rate/speed
 * comparison. Residual int32 saturation and exponent-window clamps are the
 * only truncation events; both are counted and reported.
 *
 * Shapes are the pythia-70m harness shapes from bench2 (D=512, DFF=2048,
 * L=6, 16 heads x dh 32) with a 32768-row coded lm_head. Weights are
 * fs_mat_init seeded-random labels by default; pass a .fsm container dir
 * (engine-degenerate encoder, see fs_load.c) to load a REAL coded body —
 * codec_read becomes fsm-2. Embedding/head stay synthetic and the forward
 * is still the feldspar block (no LN/residual/RoPE), so the stream is
 * datapath measurement, not pythia's language.
 * Env: FC_CTX (512 cap 512), FC_MAX_TOKENS (256), FC_TEMP (0.7),
 *      FS_ALGO (0 bitsliced | 1 vperm | 2 collapse | 3 bitsliced-w |
 *              4 sdot = CONFORMANT dequant control: TBL+SDOT integer
 *              multiply, bit-identical streams vs bitops at same YCAP),
 *      FS_YCAP (renorm width cap, default 18; sdot forces <=6),
 *      FS_DUMP_STREAM (write emitted pieces to file for cross-run diffs).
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

/* Shapes: default = the pythia-70m harness shapes (bench2/B3). Build
 * with FS_SHAPE=3b for the 3B-MoE-class config — d 1536, 22 layers,
 * ffn 4096, 48 heads x dh 32 (the B10 head width): 535M active
 * MACs/token (the feldspar block's 2-matrix FFN; neon-v1's SwiGLU is 3,
 * hence its 673M). */
#if defined(FV_SHAPE_3B)
enum { FV_D = 1536, FV_DFF = 4096, FV_L = 22, FV_DH = 32,
       FV_NCH = FV_DH / 4, FV_NH = FV_D / FV_DH, FV_VOCAB = 32768,
       FV_MAX_PROMPT = 512 };
#else
enum { FV_D = 512, FV_DFF = 2048, FV_L = 6, FV_DH = 32,
       FV_NCH = FV_DH / 4, FV_NH = FV_D / FV_DH, FV_VOCAB = 32768,
       FV_MAX_PROMPT = 512 };
#endif

/* from kernels/feldspar (feldspar_algos.c / feldspar_attn.c) */
typedef int64_t (*fs_row_fn)(const fs_acts *, const fs_mat *, int);
extern fs_row_fn fs_row_algos[5];
extern const char *fs_algo_names[5];
int fs_sdot_prepare(const fs_acts *a);
int  fs_lut_prepare(const fs_acts *, int rows);
void fs_lut_fill(const fs_acts *, int k0, int k1);
void fs_lut_commit(const fs_acts *);
void fs_acts_touch(void);
typedef struct { int T; uint8_t *klab; uint8_t *kt; int64_t *vq; } fs_kv;
void fs_attend(const uint8_t *, const uint8_t *, const fs_kv *,
               int64_t, int, int64_t *, int *);
void fs_dyadic_weights(const int64_t *, int, int64_t, int, int8_t *, int *);
extern long fs_sat_count;             /* residual int32 saturation events */

/* fs_load.c — real .fsm container loader (engine-degenerate encoder) */
int fs_load_mat(const char *path, fs_mat *m, int *base,
                char *err, size_t errlen);
int fs_load_qkv(const char *path, int nh, int dh,
                fs_mat *mq, fs_mat *mk, fs_mat *mv, int bases[3],
                char *err, size_t errlen);

/* label tables for the exact QK residual pairing (same include pattern as
 * bench2.c; tables are static per-TU) */
#include "feldspar_gen.h"

/* doubled-coordinate Hurwitz multiply, as in feldspar.c */
static void hmul_d(const int64_t x[4], const int64_t y[4], int64_t r[4]) {
    int64_t A = x[0]*y[0] - x[1]*y[1] - x[2]*y[2] - x[3]*y[3];
    int64_t B = x[0]*y[1] + x[1]*y[0] + x[2]*y[3] - x[3]*y[2];
    int64_t C = x[0]*y[2] - x[1]*y[3] + x[2]*y[0] + x[3]*y[1];
    int64_t D = x[0]*y[3] + x[1]*y[2] - x[2]*y[1] + x[3]*y[0];
    r[0]=A>>1; r[1]=B>>1; r[2]=C>>1; r[3]=D>>1;
}

static const int64_t FV_CQ = 47;   /* dyadic weight temperature (bench2/B11) */
static const int     FV_CSH = 12;

/* Spin-wait hint: `yield` on ARM, `pause` on x86. The bare ARM mnemonic
 * does not assemble on x86-64 at all, so this file could not build there. */
#if defined(__aarch64__) || defined(__arm__)
# define FS_SPIN_HINT() __asm__ volatile("yield")
#elif defined(__x86_64__) || defined(__i386__)
# define FS_SPIN_HINT() __builtin_ia32_pause()
#else
# define FS_SPIN_HINT() ((void)0)
#endif

/* Spin-pool width. Was a hardcoded 8, which silently clamped FC_THREADS on
 * any server part: a 96-core Xeon and an 8+4 Apple part both plateaued at
 * exactly 8 threads. 128 covers a dual-socket 96-core node. */
#define FS_MAXTH 128

typedef struct fv_model_s {
    int ctx, algo, exact, xattn;    /* exact: carry rho (default 1)      */
    int ycap;                       /* renorm width cap (FS_YCAP)        */
    int nth;                        /* spin-pool width (FC_THREADS)      */
    int real;                       /* weights from a real .fsm container */
    fs_mat wq[FV_L], wk[FV_L], wv[FV_L], wo[FV_L], wup[FV_L], wdn[FV_L];
    /* per-tensor exponent-ledger contribution of the real weight scale
     * (2^n fp scale + row-uniform k, min-aligned; 0 when synthetic) */
    int bq[FV_L], bk[FV_L], bv[FV_L], bo[FV_L], bup[FV_L], bdn[FV_L];
    fs_mat head;
    fs_acts acts, qa, ka;           /* working tensors (max nc = DFF/4)  */
    int64_t *y;                     /* GEMV output, max DFF              */
    int64_t *att;                   /* assembled attention output, D     */
    int64_t *hout[FV_NH]; int he[FV_NH];
    /* KV cache: [layer][head][t][...] */
    uint8_t *cklab, *ckt;           /* L*NH*ctx*NCH                      */
    int32_t *ckrho;                 /* L*NH*ctx*NCH*4 (exact mode)       */
    int64_t *cvq;                   /* L*NH*ctx*DH                       */
    int64_t *asc; int8_t *akw;      /* exact-attention scratch, NH*ctx   */
    int64_t ke_ref[FV_L], qe_ref[FV_L], ve_ref[FV_L];
    int pos;
    _Atomic long win_events;        /* exponent-window clamps (ledger)   */
    long trunc_events;              /* companding truncations (renorm)   */
    uint64_t rng;
    double *prob;                   /* sampling scratch                  */
    /* spin pool */
    pthread_t th[FS_MAXTH];
    struct fv_targ { struct fv_model_s *M; int tid; } targ[FS_MAXTH];
    _Atomic uint32_t jseq;
    _Atomic int jdone;
    volatile int jstop;
    void (*jfn)(struct fv_model_s *, int);
    const fs_acts *j_a; fs_mat *j_m; int64_t *j_y;   /* gemv job   */
    int j_l, j_pos, j_qd;                            /* attn job   */
} fv_model;

static int env_i(const char *k, int d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    int v = atoi(s); return v > 0 ? v : d;
}
static float env_f(const char *k, float d) {
    const char *s = getenv(k); if (!s || !*s) return d;
    float v = (float)atof(s); return v > 0 ? v : d;
}

static void run_job(fv_model *M, void (*fn)(fv_model *, int));
static void job_gemv(fv_model *M, int tid);
static void job_lut(fv_model *M, int tid);

static void gemv(fv_model *M, const fs_acts *a, fs_mat *m, int64_t *y) {
    if (M->algo == 4 && fs_sdot_prepare(a) != 0) {
        fprintf(stderr, "feldspar-v1: sdot prepare failed (cap/size)\n");
        exit(1);
    }
    M->j_a = a; M->j_m = m; M->j_y = y;
    /* Residual LUT: build it ACROSS THE POOL, not serially. The build is
     * O(nocc*64) independent per-chunk work, so slices write disjoint table
     * rows and need no locking. Doing it serially made the LUT lose at high
     * thread counts (measured: +45% at 8 threads, -14% at 48) because the
     * lookup scaled and the build did not. The generation counter still lets
     * consecutive GEMVs on the same acts (wq/wk/wv) reuse one build. */
    if (M->exact && fs_lut_prepare(a, m->rows)) {
        run_job(M, job_lut);
        fs_lut_commit(a);
    }
    run_job(M, job_gemv);
}
static void job_lut(fv_model *M, int tid) {
    const fs_acts *a = M->j_a;
    const int n = a->nocc;
    const int k0 = (int)((long long)n * tid / M->nth);
    const int k1 = (int)((long long)n * (tid + 1) / M->nth);
    if (k1 > k0) fs_lut_fill(a, k0, k1);
}

/* clamp a texp against the W=8 window after an ebase-drift shift; count
 * clamps as window events (same GB4-style accounting writeside applies) */
static uint8_t win_texp(fv_model *M, int t) {
    if (t < 0) { atomic_fetch_add_explicit(&M->win_events, 1,
                     memory_order_relaxed); return 0; }
    if (t > 7) { atomic_fetch_add_explicit(&M->win_events, 1,
                     memory_order_relaxed); return 7; }
    return (uint8_t)t;
}

/* ---- spin pool: rows and heads fan out; exactness is unaffected because
 * every partition writes disjoint outputs and per-row sums keep their
 * order ---- */
static void run_job(fv_model *M, void (*fn)(fv_model *, int)) {
    if (M->nth == 1) { fn(M, 0); return; }
    M->jfn = fn;
    atomic_store_explicit(&M->jdone, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
    fn(M, 0);
    while (atomic_load_explicit(&M->jdone, memory_order_acquire) < M->nth - 1)
        FS_SPIN_HINT();
}

static void *pool_worker(void *arg) {
    struct fv_targ *ta = arg;
    fv_model *M = (fv_model *)ta->M;
    uint32_t last = 0;
    for (;;) {
        uint32_t sq;
        while ((sq = atomic_load_explicit(&M->jseq, memory_order_acquire)) == last)
            FS_SPIN_HINT();
        last = sq;
        if (M->jstop) break;
        M->jfn(M, ta->tid);
        atomic_fetch_add_explicit(&M->jdone, 1, memory_order_release);
    }
    return NULL;
}

static void job_gemv(fv_model *M, int tid) {
    fs_mat *m = M->j_m;
    int N = m->rows;
    int r0 = (int)((long long)N * tid / M->nth);
    int r1 = (int)((long long)N * (tid + 1) / M->nth);
    fs_row_fn fn = fs_row_algos[M->algo];
    for (int r = r0; r < r1; r++) M->j_y[r] = fn(M->j_a, m, r);
}

/* Dyadic renormalization before each writeside: cap coordinate width at
 * 2^18 by shifting into ebase, so every downstream exact op (hnorm
 * squares in factorize4, the QK residual pairing, AV shift-adds) stays
 * inside int64. Lossless whenever the dropped low bits are zero; when
 * they are not, that IS the companding truncation of the rate dial —
 * acting only on fine residual bits, and counted. With trained,
 * residual-regularized activations these events go to zero; random
 * weights are the worst case and hit the cap every layer. */
static int64_t renorm(fv_model *M, int64_t *y, int n, int64_t ebase) {
    uint64_t mx = 0;
    for (int i = 0; i < n; i++) {
        uint64_t a = (uint64_t)(y[i] < 0 ? -y[i] : y[i]);
        if (a > mx) mx = a;
    }
    int width = 0;
    while (mx >> width) width++;
    if (width <= M->ycap) return ebase;
    int sh = width - M->ycap;
    for (int i = 0; i < n; i++) {
        if (y[i] & ((1LL << sh) - 1)) M->trunc_events++;
        y[i] >>= sh;
    }
    return ebase + sh;
}

/* code y (n quarter units at ebase) into acts via write-side factorization.
 * Exact mode keeps the odd-norm residual: factorization, not rounding. */
static void code_into(fv_model *M, fs_acts *a, const int64_t *y, int n,
                      int64_t ebase) {
    a->nc = n / 4; a->nw = (a->nc + 63) / 64;
    fs_writeside(y, n, ebase, a, M->exact);
}

/* exact attention for one head: two-path QK — angle path is one label
 * multiply, residual pairing is Re(rho_q_bar * v' * rho_k) in exact
 * doubled-coordinate arithmetic (skeleton rho=1 reduces to the fs_attend
 * score identically); then the shared dyadic-weight softmax and shift-add
 * AV mixing, matching fs_attend's output contract. */
static void attend_exact(fv_model *M, int l, int h, int pos,
                         const uint8_t *qt) {
    const uint8_t *ql = M->qa.vlab + (size_t)h * FV_NCH;
    for (int j = 0; j <= pos; j++) {
        size_t kb = (((size_t)l * FV_NH + h) * M->ctx + j) * FV_NCH;
        const uint8_t *kl = M->cklab + kb;
        const uint8_t *kt = M->ckt + kb;
        const int32_t *kr = M->ckrho + kb * 4;
        int64_t acc = 0;
        for (int c = 0; c < FV_NCH; c++) {
            uint8_t pr = FS_LMUL[ql[c]][FS_CONJ[kl[c]]];
            const int8_t *ev = FS_ELT[pr & 63];
            const int32_t *qr = M->qa.rho[(size_t)h * FV_NCH + c];
            int64_t qc[4] = { qr[0], -qr[1], -qr[2], -qr[3] };
            int64_t e4[4] = { ev[0], ev[1], ev[2], ev[3] };
            int64_t k4[4] = { kr[4*c], kr[4*c+1], kr[4*c+2], kr[4*c+3] };
            int64_t t1[4], t2[4];
            hmul_d(qc, e4, t1);
            hmul_d(t1, k4, t2);
            acc += (t2[0] << 1) << (qt[c] + kt[c] + (pr >> 6));
        }
        M->asc[(size_t)h * M->ctx + j] = acc;
    }
    int ns;
    int64_t *sc = M->asc + (size_t)h * M->ctx;
    int8_t *kw8 = M->akw + (size_t)h * M->ctx;
    fs_dyadic_weights(sc, pos + 1, FV_CQ, FV_CSH, kw8, &ns);
    int64_t *out = M->hout[h];
    memset(out, 0, sizeof(int64_t) * FV_DH);
    const int64_t *vbase = M->cvq + ((size_t)l * FV_NH + h) * M->ctx * FV_DH;
    for (int j = 0; j <= pos; j++) {
        if (kw8[j] == -128) continue;
        int sh = 9 + kw8[j];
        const int64_t *v = vbase + (size_t)j * FV_DH;
        for (int d = 0; d < FV_DH; d++) out[d] += v[d] << sh;
    }
    M->he[h] = -(9 + ns);
}

static void job_attn(fv_model *M, int tid) {
    for (int h = tid; h < FV_NH; h += M->nth) {
        uint8_t qt[FV_NCH];
        for (int c = 0; c < FV_NCH; c++)
            qt[c] = win_texp(M, M->qa.texp[h * FV_NCH + c] + M->j_qd);
        /* FS_XATTN=1 forces the exact-attention path in skeleton mode:
         * rho=1 must reproduce fs_attend's stream bit-identically */
        if (M->exact || M->xattn) {
            attend_exact(M, M->j_l, h, M->j_pos, qt);
        } else {
            fs_kv kv = { M->j_pos + 1,
                         M->cklab + ((size_t)M->j_l * FV_NH + h) * M->ctx * FV_NCH,
                         M->ckt   + ((size_t)M->j_l * FV_NH + h) * M->ctx * FV_NCH,
                         M->cvq   + ((size_t)M->j_l * FV_NH + h) * M->ctx * FV_DH };
            fs_attend(M->qa.vlab + h * FV_NCH, qt, &kv, FV_CQ, FV_CSH,
                      M->hout[h], &M->he[h]);
        }
    }
}

/* deterministic valid-label embedding for a token id */
static void embed(fv_model *M, int id) {
    uint64_t s = 0x24CE11ULL ^ ((uint64_t)id * 0x9E3779B97F4A7C15ULL);
    fs_acts *a = &M->acts;
    a->nc = FV_D / 4; a->nw = (a->nc + 63) / 64;
    for (int i = 0; i < a->nc; i++) {
        uint8_t c;
        do { c = fs_rng(&s) & 63; } while ((c & 3) == 3);
        a->vlab[i] = c;
        a->texp[i] = fs_rng(&s) & 3;
        a->rho[i][0] = 2; a->rho[i][1] = a->rho[i][2] = a->rho[i][3] = 0;
    }
    a->ebase = 0;
    fs_acts_pack(a);
}

static void forward(fv_model *M, int id, int want_logits, int64_t *logits,
                    int64_t *lg_ebase) {
    int pos = M->pos;
    embed(M, id);
    for (int l = 0; l < FV_L; l++) {
        /* q, k, v (per-tensor weight-scale base enters the ledger here) */
        gemv(M, &M->acts, &M->wq[l], M->y);
        code_into(M, &M->qa, M->y, FV_D,
                  renorm(M, M->y, FV_D, M->acts.ebase + M->bq[l]));
        fs_acts_touch();
        gemv(M, &M->acts, &M->wk[l], M->y);
        code_into(M, &M->ka, M->y, FV_D,
                  renorm(M, M->y, FV_D, M->acts.ebase + M->bk[l]));
        fs_acts_touch();
        gemv(M, &M->acts, &M->wv[l], M->y);
        int64_t ve = renorm(M, M->y, FV_D, M->acts.ebase + M->bv[l]);

        if (pos == 0) { M->qe_ref[l] = M->qa.ebase; M->ke_ref[l] = M->ka.ebase;
                        M->ve_ref[l] = ve; }
        int qd = (int)(M->qa.ebase - M->qe_ref[l]);
        int kd = (int)(M->ka.ebase - M->ke_ref[l]);
        int vd = (int)(ve - M->ve_ref[l]);

        /* append k (skeleton triples) and v (quarter units) to the cache,
         * exponents reconciled to the per-layer reference ledger */
        for (int h = 0; h < FV_NH; h++) {
            size_t kbase = (((size_t)l * FV_NH + h) * M->ctx + pos) * FV_NCH;
            for (int c = 0; c < FV_NCH; c++) {
                M->cklab[kbase + c] = M->ka.vlab[h * FV_NCH + c];
                M->ckt[kbase + c] = win_texp(M, M->ka.texp[h * FV_NCH + c] + kd);
                memcpy(M->ckrho + (kbase + c) * 4,
                       M->ka.rho[(size_t)h * FV_NCH + c], 4 * sizeof(int32_t));
            }
            size_t vbase = (((size_t)l * FV_NH + h) * M->ctx + pos) * FV_DH;
            for (int d = 0; d < FV_DH; d++) {
                int64_t v = M->y[h * FV_DH + d];
                M->cvq[vbase + d] = vd >= 0 ? v << (vd > 32 ? 32 : vd)
                                            : v >> (-vd > 32 ? 32 : -vd);
            }
        }

        /* attention: heads fan out across the pool */
        M->j_l = l; M->j_pos = pos; M->j_qd = qd;
        run_job(M, job_attn);
        int emin = M->he[0];
        for (int h = 1; h < FV_NH; h++) if (M->he[h] < emin) emin = M->he[h];
        for (int h = 0; h < FV_NH; h++) {          /* align head exponents */
            int sh = M->he[h] - emin; if (sh > 32) sh = 32;
            for (int d = 0; d < FV_DH; d++)
                M->att[h * FV_DH + d] = M->hout[h][d] << sh;
        }
        code_into(M, &M->acts, M->att, FV_D,
                  renorm(M, M->att, FV_D, M->ve_ref[l] + emin)); fs_acts_touch();

        /* wo, then the FFN pair, writeside-coded between each */
        gemv(M, &M->acts, &M->wo[l], M->y);
        code_into(M, &M->acts, M->y, FV_D,
                  renorm(M, M->y, FV_D, M->acts.ebase + M->bo[l]));
        fs_acts_touch();
        gemv(M, &M->acts, &M->wup[l], M->y);
        code_into(M, &M->acts, M->y, FV_DFF,
                  renorm(M, M->y, FV_DFF, M->acts.ebase + M->bup[l]));
        fs_acts_touch();
        gemv(M, &M->acts, &M->wdn[l], M->y);
        code_into(M, &M->acts, M->y, FV_D,
                  renorm(M, M->y, FV_D, M->acts.ebase + M->bdn[l]));
        fs_acts_touch();
    }
    if (want_logits) {
        gemv(M, &M->acts, &M->head, logits);
        *lg_ebase = M->acts.ebase;
    }
    M->pos++;
}

/* ---- sampling boundary (floats allowed: outside the exact path) ---- */
static int sample(fv_model *M, const int64_t *logits, float temp) {
    double mu = 0, sd = 0;
    for (int i = 0; i < FV_VOCAB; i++) mu += (double)logits[i];
    mu /= FV_VOCAB;
    for (int i = 0; i < FV_VOCAB; i++) {
        double d = (double)logits[i] - mu; sd += d * d;
    }
    sd = sqrt(sd / FV_VOCAB); if (sd < 1) sd = 1;
    double it = 1.0 / (temp > 0.05f ? temp : 0.05f), sum = 0;
    for (int i = 0; i < FV_VOCAB; i++) {
        M->prob[i] = exp(((double)logits[i] - mu) / sd * it);
        sum += M->prob[i];
    }
    M->rng = fs_rng(&M->rng) ? M->rng : 1;
    uint64_t r = fs_rng(&M->rng);
    double u = (double)(r >> 11) / 9007199254740992.0 * sum, c = 0;
    for (int i = 0; i < FV_VOCAB; i++) { c += M->prob[i]; if (c >= u) return i; }
    return FV_VOCAB - 1;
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
        ids[n++] = (int)(h % FV_VOCAB);
    }
    if (n == 0) ids[n++] = 1;
    return n;
}

/* ---------------- hooks (see ../../engine_feldspar.c) ---------------- */
static int g_real = 0;                /* weights loaded from a real .fsm */

const char *fs_hook_name(void) {
#if defined(FV_SHAPE_3B)
    return "qz-3B-MoE-class 535M-active 1.5bpw (exact Boolean)";
#else
    return g_real
        ? "qz-70m pythia-70m REAL coded body 1.5bpw (exact Boolean)"
        : "qz-70m 6L/512 1.5bpw (exact Boolean)";  /* pythia-70m harness shapes */
#endif
}

/* Load the coded body of a real pythia-70m .fsm container (engine-
 * degenerate encoder). Embedding and head stay synthetic — declared. */
static int load_real_container(fv_model *M, const char *dir) {
    char p[1024], err[256];
    for (int l = 0; l < FV_L; l++) {
        int b3[3];
        snprintf(p, sizeof p, "%s/gpt_neox_layers_%d_attention_"
                 "query_key_value_weight.fs", dir, l);
        if (fs_load_qkv(p, 8, 64, &M->wq[l], &M->wk[l], &M->wv[l], b3,
                        err, sizeof err)) goto fail;
        M->bq[l] = b3[0]; M->bk[l] = b3[1]; M->bv[l] = b3[2];
        snprintf(p, sizeof p, "%s/gpt_neox_layers_%d_attention_"
                 "dense_weight.fs", dir, l);
        if (fs_load_mat(p, &M->wo[l], &M->bo[l], err, sizeof err)) goto fail;
        snprintf(p, sizeof p, "%s/gpt_neox_layers_%d_mlp_"
                 "dense_h_to_4h_weight.fs", dir, l);
        if (fs_load_mat(p, &M->wup[l], &M->bup[l], err, sizeof err)) goto fail;
        snprintf(p, sizeof p, "%s/gpt_neox_layers_%d_mlp_"
                 "dense_4h_to_h_weight.fs", dir, l);
        if (fs_load_mat(p, &M->wdn[l], &M->bdn[l], err, sizeof err)) goto fail;
        if (M->wq[l].nc * 4 != FV_D || M->wup[l].rows != FV_DFF) {
            snprintf(err, sizeof err, "layer %d: container shapes do not "
                     "match this build (need pythia-70m shapes)", l);
            goto fail;
        }
    }
    fprintf(stderr, "feldspar-v1: REAL coded body loaded from %s "
            "(24 tensors, fsm-2 engine-degenerate)\n", dir);
    return 0;
fail:
    fprintf(stderr, "feldspar-v1: container load failed: %s\n", err);
    return -1;
}

void *fs_hook_load(const char *path) {
    fs_selftest();         /* refuse to run on a broken circuit */
    fv_model *M = calloc(1, sizeof *M);
    if (!M) return NULL;
    /* a directory containing manifest.json → real container */
    int want_real = 0;
    if (path && *path) {
        char mp[1024];
        snprintf(mp, sizeof mp, "%s/manifest.json", path);
        FILE *f = fopen(mp, "r");
        if (f) { want_real = 1; fclose(f); }
    }
    M->ctx = env_i("FC_CTX", 512); if (M->ctx > 512) M->ctx = 512;
    if (M->ctx < 32) M->ctx = 32;
    M->algo = env_i("FS_ALGO", 3); if (M->algo < 0 || M->algo > 4) M->algo = 3;
    M->ycap = env_i("FS_YCAP", 18);
    if (M->ycap < 4) M->ycap = 4;
    if (M->algo == 4 && M->ycap > 6) {
        M->ycap = 6;   /* sdot: doubled reconstructions must fit int8 */
        fprintf(stderr, "[feldspar] sdot: renorm cap forced to 6 "
                "(FS_YCAP) so doubled reconstructions fit int8\n");
    }
    { const char *s = getenv("FS_SKELETON");
      M->exact = !(s && *s && *s != '0');
      if (!M->exact) fprintf(stderr, "[feldspar] LOSSY: FS_SKELETON set -- "
          "residual discarded (rho=1), snapping to skeleton; NOT the exact "
          "path (see feldspar-codec-spec-v2 sec 7.3)\n"); }
    { const char *s = getenv("FS_XATTN");
      M->xattn = (s && *s && *s != '0'); }
    M->nth = env_i("FC_THREADS", 4);
    if (M->nth < 1) M->nth = 1;
    if (M->nth > FS_MAXTH) M->nth = FS_MAXTH;
    M->rng = 0x24CE11ULL;

    uint64_t seed = 0x51A2727AULL;
    size_t nlab = 0;
    if (want_real) {
        if (load_real_container(M, path)) { free(M); return NULL; }
        M->real = 1; g_real = 1;
        nlab = FV_L * (4ull * FV_D * (FV_D/4) + 2ull * FV_DFF * (FV_D/4));
    } else {
        for (int l = 0; l < FV_L; l++) {
            fs_mat_init(&M->wq[l],  FV_D,   FV_D,   &seed);
            fs_mat_init(&M->wk[l],  FV_D,   FV_D,   &seed);
            fs_mat_init(&M->wv[l],  FV_D,   FV_D,   &seed);
            fs_mat_init(&M->wo[l],  FV_D,   FV_D,   &seed);
            fs_mat_init(&M->wup[l], FV_DFF, FV_D,   &seed);
            fs_mat_init(&M->wdn[l], FV_D,   FV_DFF, &seed);
            nlab += 4ull * FV_D * (FV_D/4) + 2ull * FV_DFF * (FV_D/4);
        }
    }
    fs_mat_init(&M->head, FV_VOCAB, FV_D, &seed);   /* head stays synthetic */
    nlab += (size_t)FV_VOCAB * (FV_D / 4);

    fs_acts_alloc(&M->acts, FV_DFF / 4);
    fs_acts_alloc(&M->qa,   FV_D / 4);
    fs_acts_alloc(&M->ka,   FV_D / 4);
    M->y   = malloc(sizeof(int64_t) * (FV_VOCAB > FV_DFF ? FV_VOCAB : FV_DFF));
    M->att = malloc(sizeof(int64_t) * FV_D);
    for (int h = 0; h < FV_NH; h++) M->hout[h] = malloc(sizeof(int64_t) * FV_DH);
    M->cklab = malloc((size_t)FV_L * FV_NH * M->ctx * FV_NCH);
    M->ckt   = malloc((size_t)FV_L * FV_NH * M->ctx * FV_NCH);
    M->ckrho = malloc(sizeof(int32_t) * 4 * (size_t)FV_L * FV_NH * M->ctx * FV_NCH);
    M->cvq   = malloc(sizeof(int64_t) * (size_t)FV_L * FV_NH * M->ctx * FV_DH);
    M->asc   = malloc(sizeof(int64_t) * (size_t)FV_NH * M->ctx);
    M->akw   = malloc((size_t)FV_NH * M->ctx);
    M->prob  = malloc(sizeof(double) * FV_VOCAB);

    atomic_store(&M->jseq, 0);
    M->jstop = 0;
    for (int t = 1; t < M->nth; t++) {
        M->targ[t].M = M; M->targ[t].tid = t;
        pthread_create(&M->th[t], NULL, pool_worker, &M->targ[t]);
    }

    fprintf(stderr, "feldspar-v1: exact Boolean decode [%s], %s kernel, "
            "%.1fM coded weight labels, ctx %d, %d threads (selftest passed)\n",
            M->exact ? "lossless: residuals carried" : "skeleton (FS_SKELETON)",
            fs_algo_names[M->algo], (double)nlab / 1e6, M->ctx, M->nth);
    return M;
}

int fs_hook_decode(void *hm, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel_flag) {
    fv_model *M = hm;
    int ids[FV_MAX_PROMPT];
    int nid = tokenize(prompt, ids, FV_MAX_PROMPT);
    int max_tokens = env_i("FC_MAX_TOKENS", 256);
    float temp = env_f("FC_TEMP", 0.7f);

    M->pos = 0;                       /* fresh sequence per call */
    int64_t lg_ebase = 0;
    for (int i = 0; i < nid - 1 && M->pos < M->ctx - 1; i++) {
        if (*cancel_flag) return 0;
        forward(M, ids[i], 0, NULL, NULL);
    }
    int id = ids[nid - 1];
    char piece[8];
    static FILE *dump;                 /* FS_DUMP_STREAM: cross-run diffs */
    { const char *df = getenv("FS_DUMP_STREAM");
      if (df && *df && !dump) dump = fopen(df, "w"); }
    for (int t = 0; t < max_tokens && M->pos < M->ctx; t++) {
        if (*cancel_flag) break;
        forward(M, id, 1, M->y, &lg_ebase);
        id = sample(M, M->y, temp);
        detok(id, piece);
        if (dump) { fputs(piece, dump); fflush(dump); }
        emit(piece, ud);
    }
    return 0;
}

void fs_hook_free(void *hm) {
    fv_model *M = hm;
    if (!M) return;
    if (M->nth > 1) {
        M->jstop = 1;
        atomic_fetch_add_explicit(&M->jseq, 1, memory_order_release);
        for (int t = 1; t < M->nth; t++) pthread_join(M->th[t], NULL);
    }
    for (int l = 0; l < FV_L; l++) {
        fs_mat *ms[6] = {&M->wq[l],&M->wk[l],&M->wv[l],&M->wo[l],&M->wup[l],&M->wdn[l]};
        for (int i = 0; i < 6; i++) { free(ms[i]->wlab); free(ms[i]->kw); free(ms[i]->wpl); }
    }
    free(M->head.wlab); free(M->head.kw); free(M->head.wpl);
    /* acts internals are small; freed with the process for now */
    free(M->y); free(M->att);
    for (int h = 0; h < FV_NH; h++) free(M->hout[h]);
    free(M->cklab); free(M->ckt); free(M->ckrho); free(M->cvq);
    free(M->asc); free(M->akw); free(M->prob);
    if (M->exact)
        fprintf(stderr, "feldspar-v1: truncation events — residual int32 "
                "saturations %ld, exponent-window clamps %ld, "
                "companding renorm truncations %ld\n",
                fs_sat_count, atomic_load(&M->win_events), M->trunc_events);
    free(M);
}

const fc_conformance *fs_hook_conformance(void) {
    const char *s = getenv("FS_SKELETON");
    int skel = s && *s && *s != '0';
    const char *x = getenv("FS_XATTN");
    int xattn = x && *x && *x != '0';
    const char *al = getenv("FS_ALGO");
    int sdot = al && atoi(al) == 4;
    static fc_conformance c;
    c.codec_read = g_real
        ? "fsm-2 (real coded body, engine-degenerate encoder; embed+head "
          "synthetic; forward is the feldspar block, not pythia-faithful)"
        : "none (synthetic weights)";
    if (sdot) { c.strategy = "dequant"; c.strategy_version = "x1"; }
    else      { c.strategy = "bitops";  c.strategy_version = "v1"; }
    /* weights are S=1 labels generated on-codebook, so decode is the full
     * (trivially exact) sec 2 reconstruction; FS_SKELETON only affects the
     * activation writeside, never the weights */
    c.weight_path = sdot
        ? "dequant (TBL decode labels -> integer SDOT; same S=1 codes, "
          "full decode — bit-exact row sums vs bitops)"
        : "exact (S=1 on-codebook labels, full decode)";
    c.activation_path = skel
        ? "skeleton (b=0: residual discarded — LOSSY)"
        : "exact (b=inf; renorm/saturation truncation events counted+reported)";
    c.bit_exact = skel
        ? "no (skeleton: residual discarded, numbers change)"
        : "yes up to counted events (selftest circuit 2304/2304 golden 4/4; "
          "renorm/window/saturation truncations counted, reported at "
          "teardown — bit-exact iff all zero)";
    /* KV cache is coded, never fp: K as (label,t,rho) triples, V as int64
     * quarter units on the exponent ledger */
    if (!skel)
        c.attn = "QK exact two-path (label angle + Hurwitz residual pairing), "
                 "AV dyadic-softmax shift-add, KV cache coded "
                 "(K label+t+rho, V int64 quarter-units)";
    else if (xattn)
        c.attn = "QK skeleton triples via exact-path circuit (FS_XATTN), "
                 "AV dyadic-softmax shift-add, KV cache coded "
                 "(K label+t, V int64 quarter-units)";
    else
        c.attn = "QK skeleton triples (table+shift), "
                 "AV dyadic-softmax shift-add, KV cache coded "
                 "(K label+t, V int64 quarter-units)";
    c.multiplier_free = (skel && !xattn)
        ? "yes (table lookup + shift-add throughout; fp only at the "
          "sampling boundary)"
        : "partial (weight GEMV and AV shift-add; exact QK residual pairing "
          "uses small-integer Hurwitz multiplies; fp only at the sampling "
          "boundary)";
    if (sdot) {
        c.multiplier_free = "no (integer-multiply GEMV; dequant control)";
        if (!skel)
            c.bit_exact = "yes up to counted events (row sums equal bitops "
                "by construction; stream cross-checked bit-identical vs "
                "FS_ALGO=3 at the same YCAP; truncations counted)";
    }
    return &c;
}

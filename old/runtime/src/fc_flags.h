/* fc_flags.h — the engine knob axes, spelled once.
 *
 * Every engine exposes the same computational choices under the same env
 * vars, parsed here, so a knob position is spelled identically everywhere
 * and each engine prints its resolved positions next to its §11.3
 * conformance declaration — the knob and the declaration cannot drift
 * apart, and no mode is ever a silent default (CLAUDE.md reporting rules).
 * The axis taxonomy follows docs/feldspar-decode-engine-classes-v0_1_0.md:
 * engines decompose as angle path × residual path × weight decode × MAC,
 * and attention is declared separately (never classified by the GEMV).
 *
 * Axes (an engine parses the axes it supports; unknown values are a loud
 * startup error, never a silent fallback):
 *
 *   FS_ALGO    row-kernel realization (angle path × MAC), fs_row_algos[]:
 *              0 = bitsliced   (class I: staged plane circuit)
 *              1 = vperm       (class III angle path: staged in-register
 *                               permutes — pshufb/TBL/vperm — × class I
 *                               select-add residual tail)
 *              2 = collapse    (class I: flat ANF; measured negative)
 *              3 = bitsliced-w (class I, default)
 *              4 = sdot        (class III TBL decode × class II integer
 *                               MAC: the dequant control — conformant,
 *                               forfeits multiplier_free)
 *   FS_RESID   residual-path realization (both class-exact, bit-identical
 *              by construction — a machine choice, not a conformance
 *              mode):
 *              select = the select-add tail (class I; the universal
 *                       partner of every angle path)
 *              lut    = T-MAC-style residual LUT (class III; landed via
 *                       PR #1 harmonization; default where wired —
 *                       feldspar-v1 exact mode and moe-swa-v1 coded GEMVs,
 *                       MEASURED 2.03x on sliding-window, bit-identical)
 *   FS_ATTN    coded = QK exact two-path (spec §7.5), coded KV cache
 *                      (§7.6: K label+t+rho triples, V exact integer
 *                      quarter units, per-position encode exponents —
 *                      reconciliation at read time)
 *              skel  = b=0 pairing: residuals dropped at the attention
 *                      write side — LOSSY, a declared knob, never a
 *                      headline (CLAUDE.md rule 2)
 *              fp32  = uncoded control: leaves the format, declared
 *   FS_ATTN_W  fp     = softmax(+sinks) in deterministic fp32, fp AV
 *                       mixing — declared strategy glue, like the
 *                       sampling boundary
 *              fxp    = same fp32 softmax(+sinks), weights rounded to a
 *                       declared 2^-14 dyadic fixed-point grid, AV mixing
 *                       fully integer (bounded-width multiplies,
 *                       shift-add-decomposable per the spec 7.5 b-dial
 *                       argument)
 *              dyadic = power-of-two weight scheme, shift-only AV mixing
 *                       (strongest hardware point; MEASURED +0.34 nll on
 *                       sliding-window — a knob, not a default)
 *   FS_ROUTER  coded = router GEMV as 12-bit rows x pow2 step
 *                      (engine-quantized at load, declared) x 14-bit
 *                      activation grid — integer dot, exact given the
 *                      declared grids (int8 acts MEASURED non-transparent:
 *                      +0.017 nll via 2.7% pick flips; 14-bit acts
 *                      +0.002, 0.08% flips). Router top-k selection is
 *                      DISCRETE: logit perturbation can flip expert
 *                      choices, so engines audit flips vs the fp router
 *                      and report the count.
 *              fp32  = fp router (the trained glue, declared)
 *   FS_AGRID   activation-grid bits for the per-call pow2 grid (spec
 *              §7.1). sdot clamps the GEMV grid to 6 (int8 doubled
 *              coords); the attention pairing has int64 headroom and
 *              defaults to 14 regardless of FS_ALGO.
 *   FS_STAGES  RVQ stages used of the container's S (S=1 point from an
 *              S=2 container; a declared knob)
 */
#ifndef FC_FLAGS_H
#define FC_FLAGS_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { FC_ATTN_CODED, FC_ATTN_SKEL, FC_ATTN_FP32 } fc_attn_mode;
typedef enum { FC_AW_FP, FC_AW_FXP, FC_AW_DYADIC } fc_attn_wscheme;

typedef struct {
    int algo;                  /* FS_ALGO 0..4 (see table above)         */
    int resid_lut;             /* FS_RESID: 1 lut (default where wired),
                                  0 select — bit-exact either way        */
    fc_attn_mode attn;         /* FS_ATTN                                */
    fc_attn_wscheme attn_w;    /* FS_ATTN_W                              */
    int router_coded;          /* FS_ROUTER: 1 integer dot (12x14), 0 fp */
    int agrid_bits;            /* FS_AGRID (attention default; GEMV code
                                  may clamp per FS_ALGO)                 */
    int stages;                /* FS_STAGES, 0 = all container stages    */
} fc_flags;

static void fc_flags_die(const char *var, const char *got,
                         const char *valid) {
    fprintf(stderr, "%s=%s is not a mode; valid: %s "
            "(modes are never guessed — fix the env)\n",
            var, got ? got : "(unset)", valid);
    exit(1);
}

/* parse with per-engine defaults; loud error on unknown values */
static fc_flags fc_flags_parse(int def_algo, fc_attn_mode def_attn,
                               fc_attn_wscheme def_attn_w) {
    fc_flags f;
    const char *s;
    f.algo = (s = getenv("FS_ALGO")) && *s ? atoi(s) : def_algo;
    if (f.algo < 0 || f.algo > 4)
        fc_flags_die("FS_ALGO", s, "0 bitsliced | 1 vperm | 2 collapse | "
                     "3 bitsliced-w | 4 sdot");
    f.resid_lut = 1;
    if ((s = getenv("FS_RESID")) && *s) {
        if (!strcmp(s, "select"))   f.resid_lut = 0;
        else if (strcmp(s, "lut"))
            fc_flags_die("FS_RESID", s, "select | lut (both bit-exact; "
                         "lut auto-thresholds at 64 rows where wired)");
    }
    f.attn = def_attn;
    if ((s = getenv("FS_ATTN")) && *s) {
        if (!strcmp(s, "coded"))     f.attn = FC_ATTN_CODED;
        else if (!strcmp(s, "skel")) f.attn = FC_ATTN_SKEL;
        else if (!strcmp(s, "fp32")) f.attn = FC_ATTN_FP32;
        else fc_flags_die("FS_ATTN", s, "coded | skel | fp32");
    }
    f.attn_w = def_attn_w;
    int attn_w_explicit = 0;
    if ((s = getenv("FS_ATTN_W")) && *s) {
        attn_w_explicit = 1;
        if (!strcmp(s, "fp"))          f.attn_w = FC_AW_FP;
        else if (!strcmp(s, "fxp"))    f.attn_w = FC_AW_FXP;
        else if (!strcmp(s, "dyadic")) f.attn_w = FC_AW_DYADIC;
        else fc_flags_die("FS_ATTN_W", s, "fp | fxp | dyadic");
    }
    if (f.attn == FC_ATTN_FP32 && f.attn_w != FC_AW_FP) {
        /* fp32 attention has exactly one weight scheme; a defaulted
         * attn_w resolves to it (printed, never silent) — only an
         * EXPLICIT conflicting request is an error */
        if (attn_w_explicit)
            fc_flags_die("FS_ATTN_W", s,
                         "fp (fxp/dyadic weights need the coded cache: "
                         "FS_ATTN coded|skel)");
        f.attn_w = FC_AW_FP;
    }
    f.router_coded = 1;
    if ((s = getenv("FS_ROUTER")) && *s) {
        if (!strcmp(s, "fp32"))        f.router_coded = 0;
        else if (strcmp(s, "coded"))
            fc_flags_die("FS_ROUTER", s, "coded | fp32");
    }
    f.agrid_bits = (s = getenv("FS_AGRID")) && *s ? atoi(s) : 14;
    if (f.agrid_bits < 2 || f.agrid_bits > 20)
        fc_flags_die("FS_AGRID", s, "2..20 bits");
    f.stages = (s = getenv("FS_STAGES")) && *s ? atoi(s) : 0;
    return f;
}

/* one-line knob summary, printed at engine load next to the conformance
 * declaration */
static void fc_flags_print(const char *engine, const fc_flags *f) {
    static const char *algon[] = { "bitsliced", "vperm", "collapse",
                                   "bitsliced-w", "sdot(dequant)" };
    static const char *an[] = { "coded", "skel(LOSSY b=0)",
                                "fp32(uncoded)" };
    static const char *wn[] = { "fp", "fxp(2^-14 grid)",
                                "dyadic(+0.34 nll measured)" };
    fprintf(stderr, "%s knobs: algo=%s resid=%s attn=%s attn-w=%s "
            "router=%s agrid=%d stages=%s\n", engine, algon[f->algo],
            f->resid_lut ? "lut" : "select", an[f->attn],
            wn[f->attn_w], f->router_coded ? "int12x14(flip-audited)" : "fp32",
            f->agrid_bits,
            f->stages ? (char[]){ (char)('0' + f->stages), 0 } : "all");
}
#endif

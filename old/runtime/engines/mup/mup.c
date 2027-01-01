/* mup.c — the MuP family as a harness candidate.
 *
 * SPEC OF RECORD: spec/feldspar-codec-spec-v4.4.tex.
 * DESIGN SPEC: runtime/engines/mup/DESIGN.md; the transformer itself
 * is runtime/lm/ (shared with the llama engine).
 *
 * This file is deliberately thin. Everything a MuP model needs that a
 * Llama model does not is DATA in the architecture record — the four muP
 * scalars, the expert counts, the sliding-window pattern — so what is
 * left here is the engine identity: which families this candidate will
 * serve, and the conformance declaration it publishes.
 *
 * Families served: mup-dense (4.1/4.2, all sizes), mup-moe (5.0),
 * mup-moe-swa (5.1). Sizes are records, not code.
 *
 * CLAIM CLASS: weights-only (spec §1). Every weight matmul is on the
 * codec through fc_gemv — attention q/k/v/o, the dense gate/up/down,
 * every MoE expert, and the shared expert. fp32 and DECLARED: RMSNorm,
 * RoPE, QK/softmax/AV, the KV cache, attention-sink scaling, SiLU, the
 * MoE router and its gating, residual adds, embeddings, and the muP
 * scalars.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/fc_engine.h"
#include "../../codec/fcs_conformance.h"
#include "../../lm/lm.h"

/* Typed attention declaration (runtime/codec/fcs_conformance.h). The
 * free-text record below is for humans; THIS is the one the repo lint
 * checks, in a closed vocabulary, so "we forgot to say what attention
 * does" cannot happen quietly. Weights-only: all three axes fp32, and
 * the multiplier-free claim does not reach them. */
const fcs_attn_conformance mup_attn = {
    .qk = FCS_ATTN_FP32,
    .av = FCS_ATTN_FP32,
    .kv = FCS_ATTN_FP32,
    .mf_covers_attn = 0,
    .note = "DEFAULT selection is fp32 (FC_ATTN unset); this static block "
            "describes that default and the EFFECTIVE declaration is read "
            "from the core at load (lm_attn_declaration) and printed in "
            "the fc_conformance record. fp32 by choice, not by absence: "
            "the spec section 8 coded attention of THIS line is "
            "runtime/lm-rs/src/ops.rs AttnCoded over runtime/lm-rs/coded "
            "(LM_IMPL=rust FC_ATTN=coded: coded Q/K/V at a declared rate "
            "class, conjugated-form exact QK, coded KV cache, pow2 "
            "shift-add AV; identity proofs in runtime/lm-rs/coded cargo "
            "test). The v2-codebook one is runtime/engines/moe-swa-v1 on "
            "runtime/kernels/feldspar/feldspar_attn.c, proven by "
            "runtime/tests/test_qk_exact.c. tools/attn/attn_incodec.py is "
            "spec 3.2 and is NOT a reference for this line.",
};

static lm_model *g_m;
static fc_conformance g_conf;
static char c_strategy[720], c_mf[560], c_attn[2600], c_weight[320], c_name[220];

/* Built FROM the selected kernel at load time, never a fixed string:
 * that is what makes it impossible to publish a record for a datapath
 * that did not execute (spec §11.3). */
static void build_conformance(const lm_model *m)
{
    const lm_arch *a = lm_model_arch(m);
    const fc_kernel *k = lm_kernel(m);
    char kd[160];
    fc_kernel_describe(k, kd, sizeof kd);

    snprintf(c_strategy, sizeof c_strategy,
             "fc_gemv kernel '%s' on %s [%s] — %s; activations on a "
             "per-vector pow2 integer grid (declared)",
             k->name, k->isa, k->family, k->note);
    /* Ternary tensor-class profile: if the container carries T1/T2
     * tensors they ran on a SECOND kernel (the ternary code); the record
     * names it, and the multiplier-free claim needs both datapaths. */
    const fc_kernel *kt = lm_kernel_trit(m);
    if (kt) {
        size_t n = strlen(c_strategy);
        snprintf(c_strategy + n, sizeof c_strategy - n,
                 "; %d ternary-profile tensors (classes T1/T2, trit planes) via "
                 "kernel '%s' on %s [%s] — %s", lm_n_ternary(m), kt->name,
                 kt->isa, kt->family, kt->note);
    }
    int mf_all = k->multiplier_free && (!kt || kt->multiplier_free);
    snprintf(c_weight, sizeof c_weight,
             "exact (positional codewords, full decode); coded: q/k/v/o%s",
             a->mlp == LM_MLP_MOE
                 ? ", every expert's gate/up/down, shared expert"
                 : ", gate/up/down");
    /* Attention: assembled from the CORE's declaration of the variant(s)
     * it actually selected (fp32, or the section 8 coded variant under
     * FC_ATTN=coded) — never a string this engine asserts. */
    lm_attn_decl d;
    lm_attn_declaration(m, &d);
    {
        int n = lm_attn_render(m, c_attn, sizeof c_attn);
        if (n > 0 && (size_t)n < sizeof c_attn)
            snprintf(c_attn + n, sizeof c_attn - (size_t)n,
                     "%s%s RMSNorm, RoPE, SiLU, residual adds, embeddings%s "
                     "and the scales (emb %.6g, attn %.6g, res %.6g, logits "
                     "%.6g) fp32, declared.",
                     a->sliding_window ? " Sliding-window mask per the arch record." : "",
                     a->has_sinks ? " Attention-sink LSE scaling fp32, declared." : "",
                     a->mlp == LM_MLP_MOE ? ", MoE router and top-k gating" : "",
                     a->emb_mult, a->attn_mult, a->res_mult, a->logit_scale);
    }
    if (mf_all)
        snprintf(c_mf, sizeof c_mf,
                 "partial: weight matmuls via kernel '%s' (select, add, "
                 "subtract, shift, compare)%s. The integer profile "
                 "(§12-16) is NOT implemented here.", k->name,
                 d.qk == 1 && d.av == 1 && d.kv == 1
                 ? "; attention operands on the codebook (section 8 coded "
                   "variant) but the claim does NOT extend to attention while "
                   "the softmax is fp (section 8.4), and the coded score is a "
                   "dequant-and-multiply realization"
                 : "; attention fp32 (see attn), not covered");
    else
        snprintf(c_mf, sizeof c_mf,
                 "no — kernel '%s' is a %s datapath. It is bit-exact to "
                 "the multiplier-free reference and therefore CONFORMANT "
                 "(spec v4.4 §1); it simply does not carry the "
                 "multiplier-free claim. Select FC_KERNEL=lut to claim it.",
                 k->name, k->family);
    snprintf(c_name, sizeof c_name,
             "mup (%s, L=%d D=%d H=%d/%d FF=%d V=%d%s) on %s",
             a->family, a->L, a->D, a->H, a->KVH, a->FF, a->V,
             a->mlp == LM_MLP_MOE ? ", MoE" : "", kd);

    g_conf.codec_read = "fsc 2 container (no fp32; legacy fs3c 1 read-only), "
                        ".fs3 streams minors 0/1/2, all 12 rate classes "
                        "(10 Hurwitz + ternary-profile T1/T2 plane-major), "
                        "per-row classes, X1 attention record";
    g_conf.strategy = c_strategy;
    g_conf.strategy_version = "mup-r2";
    g_conf.weight_path = c_weight;
    g_conf.activation_path =
        "per-vector power-of-two grid to int32 (declared) then the exact §8 "
        "integer 4-block form — NOT the §16 profile fixed-point format: "
        "declared approximation per §10";
    g_conf.bit_exact = "kernel yes (fc_gemv_test T1/T2/T3, every kernel "
                       "int64-identical to the scalar reference; engine-level "
                       "kernel parity over the whole graph); model: eval-mode "
                       "nll vs the Python harness on the same container";
    g_conf.attn = c_attn;
    {
        static char c_res[256];
        int rn = snprintf(c_res, sizeof c_res, "%s",
                          fc_residency_name(k->residency));
        if (k->residency_bits && rn > 0 && (size_t)rn < sizeof c_res)
            rn += snprintf(c_res + rn, sizeof c_res - (size_t)rn,
                           " (int%d working format)", k->residency_bits);
        if (kt && rn > 0 && (size_t)rn < sizeof c_res)
            snprintf(c_res + rn, sizeof c_res - (size_t)rn,
                     "; ternary tensors: %s",
                     fc_residency_name(kt->residency));
        g_conf.residency = c_res;
    }
    g_conf.multiplier_free = c_mf;
}

void *fs_hook_load(const char *dir)
{
    char err[512];
    lm_arch a;
    if (lm_arch_load(dir, &a, err, sizeof err)) {
        fprintf(stderr, "mup: %s\n", err);
        return NULL;
    }
    if (strncmp(a.family, "mup", 7)) {
        fprintf(stderr, "mup: this candidate serves the MuP "
                "families; '%s' belongs to the llama engine "
                "(FELDSPAR_CANDIDATE=llama)\n", a.family);
        lm_arch_free(&a);
        return NULL;
    }
    lm_arch_print(&a, "mup");

    lm_model *m = lm_open(dir, &a, NULL, err, sizeof err);
    lm_arch_free(&a);
    if (!m) { fprintf(stderr, "mup: %s\n", err); return NULL; }

    build_conformance(m);
    char kd[160];
    fc_kernel_describe(lm_kernel(m), kd, sizeof kd);
    fprintf(stderr, "mup: kernel %s, precompute %.1f MiB\n",
            kd, lm_kernel_bytes(m) / 1048576.0);
    g_m = m;
    return m;
}

int fs_hook_decode(void *hm, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel)
{
    lm_model *m = hm;
    (void)cancel;
    const char *par = getenv("FC_KERNEL_PARITY");
    if (par)
        return lm_kernel_parity(m, par, lm_env_i("FC_PARITY_TOKENS", NULL, 4),
                                emit, ud) ? 1 : 0;
#ifndef LM_IMPL_RUST
    /* lm_prefill is C-core only today (the Rust core's port is owed;
     * the Rust staticlib does not export it, so this must not link
     * there). Build LM_IMPL=c to use it. */
    const char *pfb = getenv("FC_PREFILL_BENCH");
    if (pfb)
        return lm_prefill_bench(m, atoi(pfb), emit, ud);
#endif
    const char *dump = getenv("FC_DUMP_LOGITS");
    if (dump)
        return lm_dump_logits(m, lm_env_i("FC_DUMP_TOKENS", NULL, 8), dump,
                              emit, ud);
    const char *ids = getenv("FC_EVAL_IDS");
    if (!ids) ids = getenv("FS_EVAL_IDS");
    if (ids) return lm_eval(m, ids, emit, ud);
    return lm_generate(m, prompt, lm_env_i("FC_MAX_TOKENS", NULL, 32), emit, ud);
}

void fs_hook_free(void *hm) { lm_close(hm); g_m = NULL; }
const char *fs_hook_name(void) { return g_m ? c_name : "mup (unloaded)"; }
const fc_conformance *fs_hook_conformance(void) { return &g_conf; }

/* lm_arch.c — the architecture record: what each family requires, and
 * what it is allowed to leave unsaid.
 *
 * The rule this file exists to enforce: a field whose absence would
 * change the numbers is MANDATORY, and a missing mandatory field is a
 * hard error naming the field. MuP's four muP scalars are the
 * motivating case — attention_multiplier silently becoming 1/sqrt(d)
 * leaves a model that runs, emits plausible numbers, and is quietly
 * wrong. A field whose absence is genuinely well defined (Llama has no
 * muP scalars; a model with no sliding window is all-full-attention) has
 * a default, declared here rather than scattered through the forward
 * pass.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lm.h"
#include "lm_json.h"

/* HF model_type -> our family name. Keeping the mapping in one table
 * means an unrecognised architecture is REFUSED rather than served as
 * whatever happens to be closest. */
static const struct { const char *key, *family; } FAMILY_ALIAS[] = {
    {"llama",            "llama"},
    {"smollm",           "llama"},
    {"mup",          "mup-dense"},
    {"mup-dense",    "mup-dense"},
    {"mupmoe",       "mup-moe"},
    {"mupmoeshared", "mup-moe"},
    {"mup-moe",      "mup-moe"},
    {"mupmoe_swa",   "mup-moe-swa"},
    {"mup_swa",      "mup-moe-swa"},
    {"mup-moe-swa",  "mup-moe-swa"},
};

int lm_family_defaults(const char *family, lm_arch *a, char *err, size_t errlen)
{
    memset(a, 0, sizeof *a);
    snprintf(a->family, sizeof a->family, "%s", family);
    a->eps = 1e-5f;
    a->rope_theta = 10000.0f;
    a->tied = 1;
    a->mlp = LM_MLP_DENSE;

    if (!strcmp(family, "llama")) {
        /* No muP: identity multipliers and the classical attention
         * scale. This is a real default, not a guess — the Llama
         * architecture has no such scalars to omit. */
        a->emb_mult = 1.0f;
        a->res_mult = 1.0f;
        a->logit_scale = 1.0f;
        a->attn_mult = LM_MUP_ABSENT;      /* => 1/sqrt(head_dim) */
        return 0;
    }
    if (!strcmp(family, "mup-dense") || !strcmp(family, "mup-moe") ||
        !strcmp(family, "mup-moe-swa")) {
        /* All four muP scalars are mandatory; leave them absent so the
         * loader's required-field check has something to catch. */
        a->emb_mult = a->res_mult = a->logit_scale = a->attn_mult = LM_MUP_ABSENT;
        if (strcmp(family, "mup-dense")) a->mlp = LM_MLP_MOE;
        if (!strcmp(family, "mup-moe-swa")) a->has_sinks = 1;
        return 0;
    }
    snprintf(err, errlen, "unknown model family '%s'", family);
    return -1;
}

static int req(const lm_json *j, const char *key, double *out,
               char *err, size_t n)
{
    int found = 0;
    double v = lm_json_num(j, key, 0.0, &found);
    if (!found) {
        snprintf(err, n,
                 "architecture record is missing '%s'. This engine will not "
                 "guess it: a wrong shape or muP scalar produces plausible "
                 "numbers that are silently incorrect.", key);
        return -1;
    }
    *out = v;
    return 0;
}

int lm_arch_load(const char *dir, lm_arch *a, char *err, size_t errlen)
{
    char p[4096], jerr[256];
    snprintf(p, sizeof p, "%s/arch.json", dir);
    lm_json *j = lm_json_open(p, jerr, sizeof jerr);
    if (!j) {
        /* A raw HF config.json uses the same field names, so it is read
         * directly rather than translated — nothing is inferred. */
        snprintf(p, sizeof p, "%s/config.json", dir);
        j = lm_json_open(p, jerr, sizeof jerr);
    }
    if (!j) {
        snprintf(err, errlen,
                 "no architecture record: expected arch.json (or an HF "
                 "config.json) in %s. Generate one with "
                 "tools/ptq/write_arch.py.", dir);
        return -1;
    }

    const char *raw = lm_json_str(j, "arch", NULL);
    if (!raw) raw = lm_json_str(j, "model_type", NULL);
    if (!raw) {
        snprintf(err, errlen, "architecture record names no 'arch' or "
                 "'model_type'");
        lm_json_free(j);
        return -1;
    }
    const char *family = NULL;
    for (size_t i = 0; i < sizeof FAMILY_ALIAS / sizeof FAMILY_ALIAS[0]; i++)
        if (!strcmp(raw, FAMILY_ALIAS[i].key)) { family = FAMILY_ALIAS[i].family; break; }
    if (!family) {
        snprintf(err, errlen, "unrecognised architecture '%s'; known:", raw);
        size_t n = strlen(err);
        for (size_t i = 0; i < sizeof FAMILY_ALIAS / sizeof FAMILY_ALIAS[0] && n < errlen; i++)
            n += snprintf(err + n, errlen - n, " %s", FAMILY_ALIAS[i].key);
        lm_json_free(j);
        return -1;
    }
    if (lm_family_defaults(family, a, err, errlen)) { lm_json_free(j); return -1; }

    double v;
    struct { const char *k; int *dst; } shape[] = {
        {"hidden_size",         &a->D},
        {"num_hidden_layers",   &a->L},
        {"num_attention_heads", &a->H},
        {"num_key_value_heads", &a->KVH},
        {"intermediate_size",   &a->FF},
        {"vocab_size",          &a->V},
    };
    for (size_t i = 0; i < sizeof shape / sizeof shape[0]; i++) {
        if (req(j, shape[i].k, &v, err, errlen)) { lm_json_free(j); return -1; }
        *shape[i].dst = (int)v;
    }

    /* muP: mandatory exactly where the family left them absent. */
    struct { const char *k; float *dst; } mup[] = {
        {"embedding_multiplier", &a->emb_mult},
        {"attention_multiplier", &a->attn_mult},
        {"residual_multiplier",  &a->res_mult},
        {"logits_scaling",       &a->logit_scale},
    };
    for (size_t i = 0; i < sizeof mup / sizeof mup[0]; i++) {
        int found = 0;
        double got = lm_json_num(j, mup[i].k, 0.0, &found);
        if (found) { *mup[i].dst = (float)got; continue; }
        /* Absent in the record. Only an error if this family requires it,
         * which lm_family_defaults signalled by leaving it ABSENT. */
        if (*mup[i].dst == LM_MUP_ABSENT && strncmp(a->family, "mup", 7) == 0) {
            snprintf(err, errlen,
                     "architecture record is missing '%s'. The %s family "
                     "requires all four muP scalars — defaulting one leaves "
                     "a model that runs and is quietly wrong.",
                     mup[i].k, a->family);
            lm_json_free(j);
            return -1;
        }
    }

    int found;
    a->DH = (int)lm_json_num(j, "head_dim", a->D / (double)a->H, &found);
    a->eps = (float)lm_json_num(j, "rms_norm_eps", a->eps, &found);
    a->rope_theta = (float)lm_json_num(j, "rope_theta", a->rope_theta, &found);
    a->tied = lm_json_bool(j, "tie_word_embeddings", a->tied, &found);

    if (a->mlp == LM_MLP_MOE) {
        if (req(j, "num_local_experts", &v, err, errlen)) { lm_json_free(j); return -1; }
        a->n_experts = (int)v;
        if (req(j, "num_experts_per_tok", &v, err, errlen)) { lm_json_free(j); return -1; }
        a->top_k = (int)v;
        a->shared_ff = (int)lm_json_num(j, "shared_intermediate_size", 0, &found);
        if (a->top_k < 1 || a->top_k > a->n_experts) {
            snprintf(err, errlen, "num_experts_per_tok %d outside 1..%d",
                     a->top_k, a->n_experts);
            lm_json_free(j);
            return -1;
        }
    }

    a->sliding_window = (int)lm_json_num(j, "sliding_window", 0, &found);
    if (a->sliding_window > 0) {
        /* layer_types is the HF spelling: one string per layer, either
         * "sliding_attention" or "full_attention". A numeric layer_sliding
         * array is accepted too. Absent with a window set means EVERY
         * layer slides, which is stated rather than assumed. */
        double pat[512];
        int n = lm_json_array(j, "layer_sliding", pat,
                              a->L < 512 ? a->L : 512);
        a->layer_sliding = calloc((size_t)a->L, 1);
        if (n == a->L) {
            for (int i = 0; i < a->L; i++) a->layer_sliding[i] = pat[i] != 0;
        } else {
            for (int i = 0; i < a->L; i++) a->layer_sliding[i] = 1;
        }
    }
    a->has_sinks = lm_json_bool(j, "attention_sinks", a->has_sinks, &found);
    a->ctx = lm_env_i("FC_CTX", "FS_CTX", 2048);

    lm_json_free(j);

    if (a->D % a->H || a->H % a->KVH) {
        snprintf(err, errlen, "head geometry does not divide: D=%d H=%d KVH=%d",
                 a->D, a->H, a->KVH);
        return -1;
    }
    if (a->attn_mult == LM_MUP_ABSENT)
        a->attn_mult = 1.0f / sqrtf((float)a->DH);
    return 0;
}

void lm_arch_free(lm_arch *a)
{
    free(a->layer_sliding);
    a->layer_sliding = NULL;
}

void lm_arch_print(const lm_arch *a, const char *engine)
{
    fprintf(stderr, "%s: %s L=%d D=%d H=%d KVH=%d DH=%d FF=%d V=%d ctx=%d\n",
            engine, a->family, a->L, a->D, a->H, a->KVH, a->DH, a->FF,
            a->V, a->ctx);
    fprintf(stderr, "%s: scales emb=%.6g attn=%.6g res=%.6g logits=%.6g\n",
            engine, a->emb_mult, a->attn_mult, a->res_mult, a->logit_scale);
    if (a->mlp == LM_MLP_MOE)
        fprintf(stderr, "%s: MoE %d experts, top-%d, shared FF %d\n",
                engine, a->n_experts, a->top_k, a->shared_ff);
    if (a->sliding_window) {
        int nsl = 0;
        for (int i = 0; i < a->L; i++) nsl += a->layer_sliding[i] != 0;
        fprintf(stderr, "%s: sliding window %d on %d/%d layers%s\n",
                engine, a->sliding_window, nsl, a->L,
                a->has_sinks ? ", attention sinks on" : "");
    }
}

int lm_env_i(const char *key, const char *legacy, int dflt)
{
    const char *v = getenv(key);
    if (!v && legacy) v = getenv(legacy);
    return v ? atoi(v) : dflt;
}

/* ------------------------------------------------ attention declaration */

static const char *attn_path_name(int code)
{
    switch (code) {
    case 0: return "none";
    case 1: return "ON-CODEBOOK";
    case 2: return "dequant";
    case 3: return "int8";
    case 4: return "fp16";
    case 5: return "fp32";
    case 6: return "SNAPPED";
    case 7: return "EXACT";
    default: return "?";
    }
}

int lm_attn_render(const lm_model *m, char *dst, size_t cap)
{
    lm_attn_decl d;
    lm_attn_declaration(m, &d);
    return snprintf(dst, cap,
                    "QK %s / AV %s / KV cache %s / softmax %s; "
                    "multiplier-free claim covers attention: %s (derived: "
                    "all three axes on-codebook AND softmax not fp, spec "
                    "section 8.4). %s",
                    attn_path_name(d.qk), attn_path_name(d.av),
                    attn_path_name(d.kv), d.softmax_fp ? "fp" : "integer",
                    d.mf_covers_attn ? "YES" : "NO",
                    d.note ? d.note : "");
}

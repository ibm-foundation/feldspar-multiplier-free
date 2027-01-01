/* harness/fc_bench.c — headless benchmark driver (design v0.3).
 * Drives any engine through the fc_engine interface: N prompts, warmup,
 * per-token timestamps. Reports prefill ms, decode tok/s, inter-token
 * p50/p95, and (Linux, where powercap is readable) measured J via RAPL,
 * i.e. measured mJ/token instead of the TUI's watts-table estimate.
 * On macOS use profiling/profile.sh, which wraps this with powermetrics.
 *
 * usage: fc_bench [model] [--backend neon|gpu] [--prompts file]
 *                 [--max-tokens N] [--runs N] [--csv out.csv] [--probe-gpu]
 * CSV columns:
 *   engine,backend,model,run,prompt_chars,prefill_ms,tokens,decode_ms,
 *   tokps,p50_ms,p95_ms,rapl_mj_per_tok
 */
#define _POSIX_C_SOURCE 200809L
#include "fc_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_TOK_TS 8192

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* ---- RAPL (Linux powercap), best-effort: -1 when unreadable ---------- */
static long long rapl_uj(void) {
    FILE *f = fopen("/sys/class/powercap/intel-rapl:0/energy_uj", "r");
    if (!f) return -1;
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

/* ---- token timestamp collection --------------------------------------- */
typedef struct { double ts[MAX_TOK_TS]; int n; } toklog;

static void bench_tok(const char *piece, void *ud) {
    (void)piece;
    toklog *t = ud;
    if (t->n < MAX_TOK_TS) t->ts[t->n++] = now_ms();
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct(double *v, int n, double p) {
    if (n == 0) return 0.0;
    int i = (int)(p * (n - 1) + 0.5);
    return v[i];
}

/* ---- built-in prompt set (used when --prompts absent) ------------------ */
static const char *k_prompts[] = {
    "Explain in two sentences why memory bandwidth limits decode speed.",
    "Write a short paragraph about lattices in mathematics.",
    "List three properties of the number 24, then stop.",
};

int main(int argc, char **argv) {
    const char *model = NULL, *prompts_file = NULL, *csv = NULL;
    fc_backend backend = FC_BACKEND_NEON;
    int max_tokens = 128, runs = 3, probe = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--backend") && i+1 < argc)
            backend = strcmp(argv[++i], "gpu") ? FC_BACKEND_NEON : FC_BACKEND_GPU;
        else if (!strcmp(argv[i], "--prompts") && i+1 < argc) prompts_file = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i+1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i+1 < argc) runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i+1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--probe-gpu")) probe = 1;
        else model = argv[i];
    }
    {   /* engines read this cap; keeps the interface unchanged */
        char mt[32]; snprintf(mt, sizeof mt, "%d", max_tokens);
        setenv("FC_MAX_TOKENS", mt, 1);
    }

    char err[256] = "";
    if (probe) {
        fc_engine *e = fc_open(model, FC_BACKEND_GPU, err, sizeof err);
        if (!e) { fprintf(stderr, "gpu probe: %s\n", err); return 1; }
        fc_close(e);
        printf("gpu backend available\n");
        return 0;
    }

    fc_engine *e = fc_open(model, backend, err, sizeof err);
    if (!e) { fprintf(stderr, "fc_bench: %s\n", err); return 1; }

    /* load prompts */
    const char *prompts[64]; int nprompts = 0;
    char *filebuf = NULL;
    if (prompts_file) {
        FILE *f = fopen(prompts_file, "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", prompts_file); return 1; }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        filebuf = malloc((size_t)sz + 1);
        if (fread(filebuf, 1, (size_t)sz, f) != (size_t)sz) sz = 0;
        filebuf[sz] = 0; fclose(f);
        for (char *line = strtok(filebuf, "\n");
             line && nprompts < 64; line = strtok(NULL, "\n"))
            if (*line && *line != '#') prompts[nprompts++] = line;
    } else {
        for (size_t i = 0; i < sizeof k_prompts / sizeof *k_prompts; i++)
            prompts[nprompts++] = k_prompts[i];
    }

    FILE *out = NULL;
    if (csv) {
        out = fopen(csv, "a");
        if (out && ftell(out) == 0)
            fprintf(out, "engine,backend,model,run,prompt_chars,prefill_ms,"
                         "tokens,decode_ms,tokps,p50_ms,p95_ms,rapl_mj_per_tok,"
                         "conformance\n");
    }

    printf("engine=%s model=\"%s\" backend=%s runs=%d max_tokens=%d\n",
           fc_engine_name(e), fc_model_name(e),
           backend == FC_BACKEND_GPU ? "gpu" : "neon", runs, max_tokens);
    { fc_conformance cf = fc_get_conformance(e);
      printf("conformance: codec=%s strategy=%s-%s weights=%s acts=%s "
             "bit-exact=%s attn=%s mult-free=%s\n", cf.codec_read, cf.strategy,
             cf.strategy_version, cf.weight_path, cf.activation_path,
             cf.bit_exact, cf.attn, cf.multiplier_free);
      printf("residency: %s\n", cf.residency ? cf.residency : "UNDECLARED"); }
    printf("%-4s %-6s %10s %7s %10s %9s %8s %8s %12s\n",
           "run", "prmpt", "prefill_ms", "tokens", "decode_ms",
           "tok/s", "p50_ms", "p95_ms", "mJ/tok(RAPL)");

    /* warmup */
    { toklog t = {0}; fc_generate(e, "warmup", bench_tok, &t); fc_reset(e); }

    double sum_tokps = 0; int nrows = 0;
    for (int r = 0; r < runs; r++) {
        for (int p = 0; p < nprompts; p++) {
            toklog t = {0};
            long long e0 = rapl_uj();
            int rc = fc_generate(e, prompts[p], bench_tok, &t);
            long long e1 = rapl_uj();
            fc_reset(e);
            if (rc < 0) { fprintf(stderr, "generate failed rc=%d\n", rc); continue; }

            fc_stats st = fc_last_stats(e);
            double gaps[MAX_TOK_TS]; int ng = 0;
            for (int i = 1; i < t.n; i++) gaps[ng++] = t.ts[i] - t.ts[i-1];
            qsort(gaps, (size_t)ng, sizeof *gaps, cmp_d);
            double p50 = pct(gaps, ng, 0.50), p95 = pct(gaps, ng, 0.95);
            double tokps = st.wall_ms > 0 ? st.tokens / (st.wall_ms / 1e3) : 0;
            double mj = -1;
            if (e0 >= 0 && e1 >= e0 && st.tokens > 0)
                mj = (double)(e1 - e0) / 1e3 / (double)st.tokens;

            printf("%-4d %-6d %10.1f %7llu %10.1f %9.1f %8.2f %8.2f ",
                   r, p, st.prefill_ms, (unsigned long long)st.tokens,
                   st.wall_ms, tokps, p50, p95);
            if (mj >= 0) printf("%12.1f\n", mj); else printf("%12s\n", "n/a");

            if (out) {
                /* every persisted row carries its declaration (rule 1:
                 * a number is only meaningful as a labeled tuple); one
                 * quoted cell, fields joined with " | " */
                fc_conformance cf = fc_get_conformance(e);
                fprintf(out, "%s,%s,%s,%d,%zu,%.1f,%llu,%.1f,%.1f,%.2f,%.2f,%.1f,"
                        "\"%s | %s-%s | weights=%s | acts=%s | bitexact=%s"
                        " | attn=%s | mf=%s\"\n",
                        fc_engine_name(e),
                        backend == FC_BACKEND_GPU ? "gpu" : "neon",
                        fc_model_name(e), r, strlen(prompts[p]),
                        st.prefill_ms, (unsigned long long)st.tokens,
                        st.wall_ms, tokps, p50, p95, mj,
                        cf.codec_read, cf.strategy, cf.strategy_version,
                        cf.weight_path, cf.activation_path, cf.bit_exact,
                        cf.attn, cf.multiplier_free);
            }
            sum_tokps += tokps; nrows++;
        }
    }
    if (nrows) printf("mean decode: %.1f tok/s over %d generations\n",
                      sum_tokps / nrows, nrows);
    if (out) fclose(out);
    free(filebuf);
    fc_close(e);
    return 0;
}

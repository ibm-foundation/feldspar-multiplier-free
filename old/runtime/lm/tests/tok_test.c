/* tok_test.c — replay tokenizer.golden and require an EXACT id match.
 *
 * The goldens come from the authoritative `tokenizers` library
 * (tools/ptq/make_tokenizer.py --goldens), not from anything in this
 * repository. That is the whole point: a tokenizer checked only against
 * another implementation I wrote proves I made the same mistake twice,
 * and a tokenizer that is merely self-consistent silently shifts every
 * id and every downstream number with it.
 *
 *   tok_test <container-dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tok.h"

/* Undo the JSON string escaping make_tokenizer.py writes. Only the
 * escapes json.dumps actually emits for these texts. */
static int unescape(const char *in, char *out, size_t cap)
{
    size_t w = 0;
    if (*in != '"') return -1;
    in++;
    while (*in && *in != '"') {
        if (w + 5 >= cap) return -1;
        if (*in == '\\') {
            in++;
            switch (*in) {
            case 'n': out[w++] = '\n'; in++; break;
            case 't': out[w++] = '\t'; in++; break;
            case 'r': out[w++] = '\r'; in++; break;
            case '"': out[w++] = '"';  in++; break;
            case '\\': out[w++] = '\\'; in++; break;
            case 'u': {
                unsigned cp;
                if (sscanf(in + 1, "%4x", &cp) != 1) return -1;
                in += 5;
                if (cp >= 0xD800 && cp < 0xDC00 && in[0] == '\\' && in[1] == 'u') {
                    unsigned lo;
                    if (sscanf(in + 2, "%4x", &lo) == 1) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        in += 6;
                    }
                }
                if (cp < 0x80) out[w++] = (char)cp;
                else if (cp < 0x800) {
                    out[w++] = (char)(0xC0 | (cp >> 6));
                    out[w++] = (char)(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    out[w++] = (char)(0xE0 | (cp >> 12));
                    out[w++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[w++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    out[w++] = (char)(0xF0 | (cp >> 18));
                    out[w++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                    out[w++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[w++] = (char)(0x80 | (cp & 0x3F));
                }
                break;
            }
            default: out[w++] = *in++; break;
            }
        } else {
            out[w++] = *in++;
        }
    }
    out[w] = 0;
    return (int)w;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: tok_test <dir>\n"); return 2; }
    char err[256];
    lm_tok *t = lm_tok_open(argv[1], err, sizeof err);
    if (!t) { fprintf(stderr, "tok_test: %s\n", err); return 2; }

    char path[4400];
    snprintf(path, sizeof path, "%s/tokenizer.golden", argv[1]);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "tok_test: no %s\n", path); return 2; }

    printf("tokenizer: pattern %s, vocab %d\n", lm_tok_pattern(t),
           lm_tok_vocab(t));

    char *line = malloc(1 << 16);
    char *text = malloc(1 << 16);
    int *want = malloc(sizeof(int) * 8192);
    int *got  = malloc(sizeof(int) * 8192);
    int cases = 0, fails = 0, roundtrip_fails = 0;

    while (fgets(line, 1 << 16, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        int tn = unescape(line, text, 1 << 16);
        if (tn < 0) { fprintf(stderr, "tok_test: bad golden line\n"); fails++; continue; }
        int nw = 0;
        for (char *p = tab + 1; *p; ) {
            while (*p == ' ') p++;
            if (*p < '0' || *p > '9') break;
            want[nw++] = (int)strtol(p, &p, 10);
        }
        cases++;

        int ng = lm_tok_encode(t, text, got, 8192);
        int bad = (ng != nw);
        for (int i = 0; !bad && i < nw; i++) bad = got[i] != want[i];
        if (bad) {
            fails++;
            fprintf(stderr, "FAIL text=%s\n  want(%d):", line, nw);
            for (int i = 0; i < nw && i < 24; i++) fprintf(stderr, " %d", want[i]);
            fprintf(stderr, "\n  got (%d):", ng);
            for (int i = 0; i < ng && i < 24; i++) fprintf(stderr, " %d", got[i]);
            fprintf(stderr, "\n");
            continue;
        }
        /* decode(encode(x)) == x for byte-level BPE, always. */
        char rt[1 << 16];
        int rn = lm_tok_decode(t, got, ng, rt, sizeof rt);
        if (rn != tn || memcmp(rt, text, (size_t)tn)) {
            roundtrip_fails++;
            fprintf(stderr, "ROUND-TRIP FAIL text=%s\n", line);
        }
    }
    fclose(f);
    printf("%d golden cases: %d id mismatches, %d round-trip failures\n",
           cases, fails, roundtrip_fails);
    if (!cases) { fprintf(stderr, "tok_test: no cases — vacuous\n"); return 2; }
    lm_tok_free(t);
    free(line); free(text); free(want); free(got);
    if (fails || roundtrip_fails) { printf("TOKENIZER: FAIL\n"); return 1; }
    printf("TOKENIZER: exact match against the authoritative tokenizer\n");
    return 0;
}

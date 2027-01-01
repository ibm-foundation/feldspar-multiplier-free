/* lm_json.c — see lm_json.h. Flat-object JSON only, by design. */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lm_json.h"

#define LM_JSON_MAX 128

typedef struct {
    char  key[64];
    char  val[256];      /* raw token text: number, true/false, "string",
                            or the bracketed body of a flat array */
    int   is_str, is_arr;
} entry;

struct lm_json {
    entry e[LM_JSON_MAX];
    int   n;
    char *buf;
};

static const char *skip_ws(const char *p)
{
    while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
    return p;
}

/* Copy a JSON string body (between quotes), honouring \" and \\ only —
 * an architecture record has no business containing anything else. */
static const char *read_string(const char *p, char *out, size_t n)
{
    size_t k = 0;
    p++;                                  /* opening quote */
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (k + 1 < n) out[k++] = *p;
        p++;
    }
    out[k] = 0;
    return *p ? p + 1 : p;
}

lm_json *lm_json_open(const char *path, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "cannot open %s", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len < 0 || len > (1 << 20)) {
        snprintf(err, errlen, "%s: implausible size %ld", path, len);
        fclose(f);
        return NULL;
    }
    lm_json *j = calloc(1, sizeof *j);
    j->buf = malloc((size_t)len + 1);
    if (fread(j->buf, 1, (size_t)len, f) != (size_t)len) {
        snprintf(err, errlen, "%s: short read", path);
        fclose(f); lm_json_free(j); return NULL;
    }
    fclose(f);
    j->buf[len] = 0;

    const char *p = skip_ws(j->buf);
    if (*p != '{') {
        snprintf(err, errlen, "%s: expected a JSON object", path);
        lm_json_free(j);
        return NULL;
    }
    p++;
    while (1) {
        p = skip_ws(p);
        if (!*p || *p == '}') break;
        if (*p != '"') {
            snprintf(err, errlen, "%s: expected a key near '%.16s'", path, p);
            lm_json_free(j); return NULL;
        }
        if (j->n >= LM_JSON_MAX) {
            snprintf(err, errlen, "%s: more than %d keys", path, LM_JSON_MAX);
            lm_json_free(j); return NULL;
        }
        entry *e = &j->e[j->n];
        memset(e, 0, sizeof *e);
        p = read_string(p, e->key, sizeof e->key);
        p = skip_ws(p);
        if (*p != ':') {
            snprintf(err, errlen, "%s: key '%s' has no value", path, e->key);
            lm_json_free(j); return NULL;
        }
        p = skip_ws(p + 1);
        if (*p == '"') {
            e->is_str = 1;
            p = read_string(p, e->val, sizeof e->val);
        } else if (*p == '[') {
            e->is_arr = 1;
            const char *q = strchr(p, ']');
            if (!q) {
                snprintf(err, errlen, "%s: key '%s': unterminated array "
                         "(nested arrays are not supported)", path, e->key);
                lm_json_free(j); return NULL;
            }
            size_t k = (size_t)(q - p - 1);
            if (k >= sizeof e->val) k = sizeof e->val - 1;
            memcpy(e->val, p + 1, k);
            e->val[k] = 0;
            p = q + 1;
        } else if (*p == '{') {
            /* Nested objects are skipped, not parsed: an HF config.json
             * has several (rope_scaling, quantization_config) and none of
             * them belong to the architecture record. Skipping keeps this
             * reader able to read a raw config.json directly. */
            int depth = 0;
            while (*p) {
                if (*p == '{') depth++;
                else if (*p == '}' && --depth == 0) { p++; break; }
                else if (*p == '"') { char tmp[2]; p = read_string(p, tmp, 1); continue; }
                p++;
            }
            continue;                     /* entry not recorded */
        } else {
            size_t k = 0;
            while (*p && *p != ',' && *p != '}' && !isspace((unsigned char)*p)) {
                if (k + 1 < sizeof e->val) e->val[k++] = *p;
                p++;
            }
            e->val[k] = 0;
        }
        j->n++;
    }
    return j;
}

void lm_json_free(lm_json *j)
{
    if (!j) return;
    free(j->buf);
    free(j);
}

static const entry *find(const lm_json *j, const char *key)
{
    for (int i = 0; i < j->n; i++)
        if (!strcmp(j->e[i].key, key)) return &j->e[i];
    return NULL;
}

double lm_json_num(const lm_json *j, const char *key, double dflt, int *found)
{
    const entry *e = j ? find(j, key) : NULL;
    if (found) *found = e && !e->is_str && !e->is_arr && strcmp(e->val, "null");
    if (!e || e->is_str || e->is_arr || !strcmp(e->val, "null")) return dflt;
    return atof(e->val);
}

int lm_json_bool(const lm_json *j, const char *key, int dflt, int *found)
{
    const entry *e = j ? find(j, key) : NULL;
    if (found) *found = e != NULL;
    if (!e) return dflt;
    return !strcmp(e->val, "true") || !strcmp(e->val, "1");
}

const char *lm_json_str(const lm_json *j, const char *key, const char *dflt)
{
    const entry *e = j ? find(j, key) : NULL;
    return (e && e->is_str) ? e->val : dflt;
}

int lm_json_array(const lm_json *j, const char *key, double *out, int max)
{
    const entry *e = j ? find(j, key) : NULL;
    if (!e || !e->is_arr) return -1;
    int n = 0;
    const char *p = e->val;
    while (*p && n < max) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (!*p) break;
        char *end;
        double v = strtod(p, &end);
        if (end == p) break;
        out[n++] = v;
        p = end;
    }
    return n;
}

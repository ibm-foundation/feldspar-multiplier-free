/* lm_json.h — a deliberately small JSON reader for one job: reading the
 * flat architecture record (`arch.json`) that sits beside a container.
 *
 * Scope is the point. It handles a single flat object of numbers, bools,
 * strings, and flat arrays — which is exactly what an architecture record
 * is. It is not a general JSON parser and must not grow into one; if a
 * future record needs nesting, that is a signal the record is carrying
 * something that belongs elsewhere.
 */
#ifndef LM_JSON_H
#define LM_JSON_H

#include <stddef.h>

typedef struct lm_json lm_json;

/* Parse a file. Returns NULL with a message in err on failure. */
lm_json *lm_json_open(const char *path, char *err, size_t errlen);
void     lm_json_free(lm_json *j);

/* Lookups. `found` (may be NULL) distinguishes "absent" from "present and
 * equal to the default" — the difference matters for a multiplier whose
 * legitimate value is 1.0. */
double      lm_json_num(const lm_json *j, const char *key, double dflt, int *found);
int         lm_json_bool(const lm_json *j, const char *key, int dflt, int *found);
const char *lm_json_str(const lm_json *j, const char *key, const char *dflt);

/* Flat array of numbers, e.g. a per-layer sliding-window pattern.
 * Writes at most max values, returns the count present (or -1 if the key
 * is absent or is not an array). */
int lm_json_array(const lm_json *j, const char *key, double *out, int max);

#endif /* LM_JSON_H */

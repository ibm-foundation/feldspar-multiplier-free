/* tok.h — byte-level BPE tokenizer for the LM engines.
 *
 * Reads `tokenizer.fct`, produced by tools/ptq/make_tokenizer.py from an
 * HF tokenizer.json. The conversion does everything that needs Unicode
 * tables or JSON: vocabulary entries arrive as RAW BYTES (the byte-level
 * alphabet already undone), and the \p{L} / \p{N} codepoint classes
 * arrive as explicit ranges. So this file handles bytes and a fixed
 * pre-tokenizer pattern, and nothing else.
 *
 * Correctness is defined by the authoritative library, not by this
 * implementation: tok_test replays `tokenizer.golden`, whose ids come
 * from `tokenizers` itself, and requires an exact match. A tokenizer that
 * is merely self-consistent is worthless — it silently shifts every id
 * and every downstream number with it.
 */
#ifndef LM_TOK_H
#define LM_TOK_H

#include <stddef.h>
#include <stdint.h>

typedef struct lm_tok lm_tok;

/* Load <dir>/tokenizer.fct. Returns NULL (message in err) if absent or
 * malformed; absence is not an error the caller must treat as fatal —
 * the engines fall back to token-id prompts and say so. */
lm_tok *lm_tok_open(const char *dir, char *err, size_t errlen);
void    lm_tok_free(lm_tok *t);

int         lm_tok_vocab(const lm_tok *t);
/* Bytes with no single-byte token. Nonzero is normal for some
 * vocabularies (SmolLM2 omits 21, mostly invalid UTF-8 lead bytes);
 * encoding fails loudly if one is actually hit. */
int         lm_tok_missing_bytes(const lm_tok *t);
const char *lm_tok_pattern(const lm_tok *t);   /* "cl100k" | "gpt2" */

/* Encode UTF-8 text. Writes at most max ids, returns the number written,
 * or -1 if the text needs more room than max. */
int lm_tok_encode(const lm_tok *t, const char *text, int *ids, int max);

/* Decode ids to UTF-8 into buf. Returns the number of bytes written
 * (excluding the NUL), or -1 if buf is too small. */
int lm_tok_decode(const lm_tok *t, const int *ids, int n, char *buf, size_t cap);

/* Bytes of one token, for streaming a piece at a time. Returns NULL for
 * an out-of-range id; *len is set on success. */
const char *lm_tok_piece(const lm_tok *t, int id, int *len);

#endif /* LM_TOK_H */

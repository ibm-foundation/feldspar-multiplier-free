/* tok.c — byte-level BPE: pre-tokenizer split, merge loop, decode.
 *
 * See tok.h. The two pre-tokenizer patterns are hand-written matchers
 * rather than a regex engine, because they are fixed and small — but they
 * are implemented with the backtracking the originals actually require,
 * not with an approximation that happens to agree on ASCII. The two
 * places that matters are noted at their branches.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tok.h"

#define PAT_GPT2   0
#define PAT_CL100K 1
#define FLAG_ADD_PREFIX_SPACE  (1u << 0)
#define FLAG_INDIVIDUAL_DIGITS (1u << 1)

typedef struct { uint32_t lo, hi; } range;
typedef struct { uint32_t id; uint16_t len; char *b; } entry;
typedef struct { uint64_t key; uint32_t rank, res; } mrec;

struct lm_tok {
    uint32_t flags, pattern;
    int n_vocab, n_merges, n_added;
    entry *vocab;                 /* by id, may have holes for added ids */
    int    max_id;
    entry *added; uint8_t *added_special;
    range *letters; int n_letters;
    range *numbers; int n_numbers;

    /* byte -> single-byte token id */
    int byte_id[256];

    /* open-addressed map (left<<32|right) -> {rank, result} */
    mrec  *mh; uint32_t mh_mask;

    int n_missing;                /* bytes with no single-byte token */

    char  *blob;
};

/* --------------------------------------------------------- unicode */

static int in_ranges(const range *r, int n, uint32_t cp)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (cp < r[m].lo) hi = m - 1;
        else if (cp > r[m].hi) lo = m + 1;
        else return 1;
    }
    return 0;
}

static int is_L(const lm_tok *t, uint32_t cp) { return in_ranges(t->letters, t->n_letters, cp); }
static int is_N(const lm_tok *t, uint32_t cp) { return in_ranges(t->numbers, t->n_numbers, cp); }

/* Unicode White_Space, which is what the Rust regex crate's \s means.
 * Short and exact, so it is spelled out rather than approximated by
 * isspace() — which would miss NBSP and the U+2000 block. */
static int is_S(uint32_t cp)
{
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 ||
           cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

/* Decode one UTF-8 codepoint. Returns bytes consumed (>=1 always, so a
 * malformed byte advances rather than looping). */
static int u8next(const char *s, size_t n, uint32_t *cp)
{
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && n >= 2) { *cp = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F); return 2; }
    if ((c & 0xF0) == 0xE0 && n >= 3) { *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F); return 3; }
    if ((c & 0xF8) == 0xF0 && n >= 4) { *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) | ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F); return 4; }
    *cp = c;
    return 1;
}

/* ------------------------------------------------------------ load */

static uint32_t rd32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static uint16_t rd16(const uint8_t **p) { uint16_t v; memcpy(&v, *p, 2); *p += 2; return v; }

lm_tok *lm_tok_open(const char *dir, char *err, size_t errlen)
{
    char path[4400];
    snprintf(path, sizeof path, "%s/tokenizer.fct", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "no tokenizer.fct in %s", dir); return NULL; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)len);
    if (!buf || fread(buf, 1, (size_t)len, f) != (size_t)len) {
        snprintf(err, errlen, "%s: short read", path);
        fclose(f); free(buf); return NULL;
    }
    fclose(f);
    if (len < 36 || memcmp(buf, "FCTK", 4)) {
        snprintf(err, errlen, "%s: bad magic", path);
        free(buf); return NULL;
    }

    lm_tok *t = calloc(1, sizeof *t);
    t->blob = (char *)buf;
    const uint8_t *p = buf + 4;
    uint32_t ver = rd32(&p);
    if (ver != 1) { snprintf(err, errlen, "%s: version %u", path, ver); goto bad; }
    t->flags = rd32(&p);
    t->pattern = rd32(&p);
    t->n_vocab = (int)rd32(&p);
    t->n_merges = (int)rd32(&p);
    t->n_added = (int)rd32(&p);
    t->n_letters = (int)rd32(&p);
    t->n_numbers = (int)rd32(&p);

    /* Pass 1: vocab entries point into the file buffer, no copying. */
    entry *ve = calloc((size_t)t->n_vocab, sizeof *ve);
    int maxid = 0;
    for (int i = 0; i < t->n_vocab; i++) {
        ve[i].id = rd32(&p);
        ve[i].len = rd16(&p);
        ve[i].b = (char *)p;
        p += ve[i].len;
        if ((int)ve[i].id > maxid) maxid = (int)ve[i].id;
    }
    mrec *mr = calloc((size_t)t->n_merges, sizeof *mr);
    for (int i = 0; i < t->n_merges; i++) {
        uint32_t l = rd32(&p), r = rd32(&p), res = rd32(&p);
        mr[i].key = ((uint64_t)l << 32) | r;
        mr[i].rank = (uint32_t)i;
        mr[i].res = res;
    }
    t->added = calloc((size_t)(t->n_added ? t->n_added : 1), sizeof *t->added);
    t->added_special = calloc((size_t)(t->n_added ? t->n_added : 1), 1);
    for (int i = 0; i < t->n_added; i++) {
        t->added[i].id = rd32(&p);
        t->added_special[i] = *p++;
        t->added[i].len = rd16(&p);
        t->added[i].b = (char *)p;
        p += t->added[i].len;
        if ((int)t->added[i].id > maxid) maxid = (int)t->added[i].id;
    }
    t->letters = (range *)p; p += (size_t)t->n_letters * 8;
    t->numbers = (range *)p; p += (size_t)t->n_numbers * 8;
    if (p > buf + len) { snprintf(err, errlen, "%s: truncated", path); free(ve); free(mr); goto bad; }

    /* id -> entry, dense. */
    t->max_id = maxid;
    t->vocab = calloc((size_t)maxid + 1, sizeof *t->vocab);
    for (int i = 0; i < t->n_vocab; i++) t->vocab[ve[i].id] = ve[i];
    for (int i = 0; i < t->n_added; i++) t->vocab[t->added[i].id] = t->added[i];

    /* byte -> id, from the single-byte vocab entries. Byte-level BPE
     * guarantees all 256 exist; if one is missing the file is not what it
     * claims to be, and encoding would silently drop bytes. */
    for (int i = 0; i < 256; i++) t->byte_id[i] = -1;
    for (int i = 0; i < t->n_vocab; i++)
        if (ve[i].len == 1) t->byte_id[(unsigned char)ve[i].b[0]] = (int)ve[i].id;
    /* Not every byte-level vocabulary covers all 256. SmolLM2 omits 21,
     * of which 0xC0/0xC1/0xF5-0xFF can never occur in valid UTF-8 and the
     * rest are rare control characters. So a gap is NOT a load error —
     * refusing here would reject a tokenizer that is perfectly usable for
     * every text it will ever see. It becomes an error only if such a
     * byte is actually encountered, where lm_tok_encode fails loudly
     * rather than dropping it and returning ids that are quietly wrong. */
    t->n_missing = 0;
    for (int i = 0; i < 256; i++)
        if (t->byte_id[i] < 0) t->n_missing++;

    /* merge hash: power-of-two, linear probing. */
    uint32_t cap = 16;
    while (cap < (uint32_t)t->n_merges * 2) cap <<= 1;
    t->mh_mask = cap - 1;
    t->mh = calloc(cap, sizeof *t->mh);
    for (uint32_t i = 0; i < cap; i++) t->mh[i].rank = 0xFFFFFFFFu;
    for (int i = 0; i < t->n_merges; i++) {
        uint64_t k = mr[i].key;
        uint32_t h = (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 40) & t->mh_mask;
        while (t->mh[h].rank != 0xFFFFFFFFu) {
            if (t->mh[h].key == k) break;      /* keep the earlier (better) rank */
            h = (h + 1) & t->mh_mask;
        }
        if (t->mh[h].rank == 0xFFFFFFFFu) {
            t->mh[h].key = k; t->mh[h].rank = mr[i].rank; t->mh[h].res = mr[i].res;
        }
    }
    free(ve); free(mr);
    return t;
bad:
    free(t->added); free(t->added_special); free(t->blob); free(t);
    return NULL;
}

void lm_tok_free(lm_tok *t)
{
    if (!t) return;
    free(t->vocab); free(t->added); free(t->added_special);
    free(t->mh); free(t->blob); free(t);
}

int lm_tok_vocab(const lm_tok *t) { return t->max_id + 1; }
int lm_tok_missing_bytes(const lm_tok *t) { return t->n_missing; }
const char *lm_tok_pattern(const lm_tok *t)
{
    return t->pattern == PAT_CL100K ? "cl100k" : "gpt2";
}

const char *lm_tok_piece(const lm_tok *t, int id, int *len)
{
    if (id < 0 || id > t->max_id || !t->vocab[id].b) return NULL;
    *len = t->vocab[id].len;
    return t->vocab[id].b;
}

/* ------------------------------------------------------ merge loop */

static int lookup_merge(const lm_tok *t, uint32_t l, uint32_t r,
                        uint32_t *rank, uint32_t *res)
{
    uint64_t k = ((uint64_t)l << 32) | r;
    uint32_t h = (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 40) & t->mh_mask;
    while (t->mh[h].rank != 0xFFFFFFFFu) {
        if (t->mh[h].key == k) { *rank = t->mh[h].rank; *res = t->mh[h].res; return 1; }
        h = (h + 1) & t->mh_mask;
    }
    return 0;
}

/* Standard BPE: repeatedly apply the lowest-ranked adjacent merge.
 * Pieces are short (a word), so the simple repeated scan is fine and is
 * obviously correct, which matters more here than constant factors. */
static int bpe(const lm_tok *t, const char *s, int n, int *out, int max)
{
    if (n <= 0) return 0;
    int *sym = malloc((size_t)n * sizeof *sym);
    for (int i = 0; i < n; i++) {
        sym[i] = t->byte_id[(unsigned char)s[i]];
        if (sym[i] < 0) {
            fprintf(stderr, "lm_tok: byte 0x%02x has no token in this "
                    "vocabulary; refusing to encode rather than drop it\n",
                    (unsigned char)s[i]);
            free(sym);
            return -1;
        }
    }
    int len = n;
    for (;;) {
        uint32_t best = 0xFFFFFFFFu, res = 0;
        int at = -1;
        for (int i = 0; i + 1 < len; i++) {
            uint32_t rk, rs;
            if (lookup_merge(t, (uint32_t)sym[i], (uint32_t)sym[i + 1], &rk, &rs)
                && rk < best) { best = rk; res = rs; at = i; }
        }
        if (at < 0) break;
        sym[at] = (int)res;
        memmove(sym + at + 1, sym + at + 2, (size_t)(len - at - 2) * sizeof *sym);
        len--;
    }
    if (len > max) { free(sym); return -1; }
    memcpy(out, sym, (size_t)len * sizeof *out);
    free(sym);
    return len;
}

/* -------------------------------------------------- pre-tokenizer */

/* Length in bytes of the piece starting at s[0..n), per the pattern.
 * Always returns >= 1. */
static int piece_len(const lm_tok *t, const char *s, size_t n)
{
    uint32_t cp;
    int w = u8next(s, n, &cp);

    /* 1. contractions. cl100k is case-insensitive here, gpt2 is not. */
    if (cp == '\'' && n >= 2) {
        int ci = (t->pattern == PAT_CL100K);
        char c1 = s[1], c2 = n >= 3 ? s[2] : 0;
        char l1 = (char)(c1 >= 'A' && c1 <= 'Z' && ci ? c1 + 32 : c1);
        char l2 = (char)(c2 >= 'A' && c2 <= 'Z' && ci ? c2 + 32 : c2);
        if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') return 2;
        if (n >= 3 && ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') ||
                       (l1 == 'l' && l2 == 'l'))) return 3;
    }

    if (t->pattern == PAT_CL100K) {
        /* 2. [^\r\n\p{L}\p{N}]? \p{L}+  — the optional leading char is
         *    only taken if at least one letter follows, so this needs the
         *    same backtracking the regex does. */
        int off = 0;
        if (cp != '\r' && cp != '\n' && !is_L(t, cp) && !is_N(t, cp)) {
            uint32_t c2;
            int w2 = (size_t)w < n ? u8next(s + w, n - w, &c2) : 0;
            if (w2 && is_L(t, c2)) off = w;
        }
        if (off || is_L(t, cp)) {
            size_t i = (size_t)off;
            int any = 0;
            while (i < n) {
                uint32_t c;
                int ww = u8next(s + i, n - i, &c);
                if (!is_L(t, c)) break;
                i += ww; any = 1;
            }
            if (any) return (int)i;
        }
        /* 3. \p{N}{1,3} — at most three, which is why "1234" splits. */
        if (is_N(t, cp)) {
            size_t i = 0;
            for (int k = 0; k < 3 && i < n; k++) {
                uint32_t c;
                int ww = u8next(s + i, n - i, &c);
                if (!is_N(t, c)) break;
                i += ww;
            }
            return (int)i;
        }
    } else {
        /* gpt2: " ?\p{L}+" and " ?\p{N}+" */
        int off = 0;
        uint32_t c0 = cp;
        if (cp == ' ' && (size_t)w < n) {
            uint32_t c2;
            u8next(s + w, n - w, &c2);
            if (is_L(t, c2) || is_N(t, c2)) { off = w; c0 = c2; }
        }
        if (is_L(t, c0) || is_N(t, c0)) {
            int want_letter = is_L(t, c0);
            size_t i = (size_t)off;
            while (i < n) {
                uint32_t c;
                int ww = u8next(s + i, n - i, &c);
                if (want_letter ? !is_L(t, c) : !is_N(t, c)) break;
                i += ww;
            }
            return (int)i;
        }
    }

    /* 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"  (gpt2 omits the trailing [\r\n]*) */
    {
        int off = 0;
        uint32_t c0 = cp;
        if (cp == ' ' && (size_t)w < n) {
            uint32_t c2;
            int w2 = u8next(s + w, n - w, &c2);
            if (w2 && !is_S(c2) && !is_L(t, c2) && !is_N(t, c2)) { off = w; c0 = c2; }
        }
        if (!is_S(c0) && !is_L(t, c0) && !is_N(t, c0)) {
            size_t i = (size_t)off;
            int any = 0;
            while (i < n) {
                uint32_t c;
                int ww = u8next(s + i, n - i, &c);
                if (is_S(c) || is_L(t, c) || is_N(t, c)) break;
                i += ww; any = 1;
            }
            if (any) {
                if (t->pattern == PAT_CL100K)
                    while (i < n && (s[i] == '\r' || s[i] == '\n')) i++;
                return (int)i;
            }
        }
    }

    if (is_S(cp)) {
        /* Measure the whole whitespace run once; branches 5-7 all carve
         * out of it. */
        size_t run = 0;
        while (run < n) {
            uint32_t c;
            int ww = u8next(s + run, n - run, &c);
            if (!is_S(c)) break;
            run += ww;
        }
        if (t->pattern == PAT_CL100K) {
            /* 5. \s*[\r\n]+ — greedy \s* backtracks until at least one
             *    CR/LF remains, so the match ends at the LAST CR/LF in
             *    the run. */
            size_t last = 0;
            for (size_t i = 0; i < run; i++)
                if (s[i] == '\r' || s[i] == '\n') last = i + 1;
            if (last) return (int)last;
        }
        /* 6. \s+(?!\S) — greedy, then backtrack one so the lookahead
         *    holds. If the run ends the text, it is taken whole;
         *    otherwise the last whitespace char is left to attach to the
         *    following word. This is the rule that puts the space on the
         *    front of " word", and getting it wrong shifts every id. */
        if (run == n) return (int)run;
        if (run > 1) return (int)(run - 1);
        /* 7. \s+ */
        return (int)run;
    }
    return w;
}

/* --------------------------------------------------------- encode */

static int emit_piece(const lm_tok *t, const char *s, int n, int *ids,
                      int max, int *k)
{
    if (n <= 0) return 0;
    if (*k >= max) return -1;
    int got = bpe(t, s, n, ids + *k, max - *k);
    if (got < 0) return -1;
    *k += got;
    return 0;
}

/* A span of ordinary text: optionally split on digits first (the HF
 * `Digits` pre-tokenizer stage, which runs BEFORE the ByteLevel regex and
 * therefore separates each digit from its neighbours AND from any leading
 * space), then apply the pattern to each remaining run. */
static int flush_span(const lm_tok *t, const char *s, size_t n, int *ids,
                      int max, int *k)
{
    if (!(t->flags & FLAG_INDIVIDUAL_DIGITS)) {
        for (size_t j = 0; j < n; ) {
            int pl = piece_len(t, s + j, n - j);
            if (emit_piece(t, s + j, pl, ids, max, k)) return -1;
            j += (size_t)pl;
        }
        return 0;
    }
    /* The HF `Digits` stage splits on the UNICODE numeric property, not
     * on ASCII 0-9. Getting that wrong keeps U+2160 ROMAN NUMERAL ONE,
     * U+0663 ARABIC-INDIC THREE and friends glued to their neighbours,
     * which is invisible on English text and wrong everywhere else — it
     * was 99 of 760 golden cases. */
    size_t j = 0, run = 0;
    while (j < n) {
        uint32_t cp;
        int w = u8next(s + j, n - j, &cp);
        if (is_N(t, cp)) {
            for (size_t q = run; q < j; ) {
                int pl = piece_len(t, s + q, j - q);
                if (emit_piece(t, s + q, pl, ids, max, k)) return -1;
                q += (size_t)pl;
            }
            if (emit_piece(t, s + j, w, ids, max, k)) return -1;
            j += (size_t)w;
            run = j;
        } else {
            j += (size_t)w;
        }
    }
    for (size_t q = run; q < n; ) {
        int pl = piece_len(t, s + q, n - q);
        if (emit_piece(t, s + q, pl, ids, max, k)) return -1;
        q += (size_t)pl;
    }
    return 0;
}

int lm_tok_encode(const lm_tok *t, const char *text, int *ids, int max)
{
    size_t n = strlen(text);
    int k = 0;

    /* Added tokens are matched on the raw text BEFORE any splitting, and
     * longest-first so "<|end_of_text|>" wins over any prefix of it. */
    size_t i = 0;
    size_t seg = 0;
    while (i < n) {
        int hit = -1;
        size_t hitlen = 0;
        for (int a = 0; a < t->n_added; a++) {
            size_t L = t->added[a].len;
            if (L > hitlen && i + L <= n && !memcmp(text + i, t->added[a].b, L)) {
                hit = a; hitlen = L;
            }
        }
        if (hit < 0) { i++; continue; }
        /* flush the normal text before the added token */
        if (flush_span(t, text + seg, i - seg, ids, max, &k)) return -1;
        if (k >= max) return -1;
        ids[k++] = (int)t->added[hit].id;
        i += hitlen;
        seg = i;
    }
    if (flush_span(t, text + seg, n - seg, ids, max, &k)) return -1;
    return k;
}

int lm_tok_decode(const lm_tok *t, const int *ids, int n, char *buf, size_t cap)
{
    size_t w = 0;
    for (int i = 0; i < n; i++) {
        int len;
        const char *p = lm_tok_piece(t, ids[i], &len);
        if (!p) continue;
        if (w + (size_t)len + 1 > cap) return -1;
        memcpy(buf + w, p, (size_t)len);
        w += (size_t)len;
    }
    buf[w] = 0;
    return (int)w;
}

#!/usr/bin/env python3
"""Convert an HF tokenizer.json into the compact binary the C engine reads,
and generate goldens from the AUTHORITATIVE tokenizer.

Two things are deliberately separated:

  - the CONVERSION is plain-json only, so it runs anywhere;
  - the GOLDENS come from the real `tokenizers` library. A C tokenizer
    checked only against a Python one I also wrote proves that I made the
    same mistake twice. The goldens are the thing that makes the check
    mean something, so `--goldens` requires the real library and says so
    if it is missing rather than quietly emitting weaker evidence.

WHAT IS SUPPORTED, and what happens otherwise. Byte-level BPE with one of
two pre-tokenizer regexes:

  cl100k   (?i:'s|'t|...)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|...
           every MuP tokenizer checked (4.0-micro, 4.1-3b, sliding-window)
  gpt2     the classic ByteLevel(use_regex=true) pattern; SmolLM2, gpt2

Anything else — a normalizer, an unknown Split regex, a non-BPE model —
is REFUSED with the reason. Silently falling back to a nearby pattern
would produce a tokenizer that works on ASCII and diverges on real text,
which is the worst possible failure mode: invisible in testing, wrong in
production.

  python3 tools/ptq/make_tokenizer.py --tokenizer-json PATH --out DIR
  python3 tools/ptq/make_tokenizer.py --model example-org/dense-model \\
        --out DIR --goldens --golden-python .../tokvenv/bin/python
"""
import argparse
import glob
import json
import os
import struct
import subprocess
import sys
import unicodedata

MAGIC = b"FCTK"
VERSION = 1

PAT_GPT2 = 0
PAT_CL100K = 1

CL100K_RE = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
             "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
             "\\s+(?!\\S)|\\s+")

FLAG_ADD_PREFIX_SPACE = 1 << 0
FLAG_INDIVIDUAL_DIGITS = 1 << 1


def bytes_to_unicode():
    """GPT-2's byte<->printable-codepoint map (the 'ByteLevel' alphabet)."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip([chr(c) for c in cs], bs))


UNI2BYTE = bytes_to_unicode()


def token_to_bytes(tok):
    """A vocab entry lives in the byte-level alphabet; recover raw bytes.

    Doing this at CONVERSION time is what keeps the C side free of any
    Unicode handling for the vocabulary: it only ever compares bytes."""
    try:
        return bytes(UNI2BYTE[ch] for ch in tok)
    except KeyError as e:
        raise SystemExit(f"vocab token {tok!r} contains {e} which is not in "
                         f"the byte-level alphabet — this is not a "
                         f"byte-level BPE tokenizer")


def class_ranges(pred):
    """Contiguous codepoint ranges where pred holds, over all of Unicode.

    Emitted as data rather than approximated in C. A hand-rolled 'non-ASCII
    is probably a letter' rule is right for English and wrong for the
    scripts that most need it."""
    out = []
    lo = None
    for cp in range(0x110000):
        if pred(cp):
            if lo is None:
                lo = cp
        elif lo is not None:
            out.append((lo, cp - 1))
            lo = None
    if lo is not None:
        out.append((lo, 0x10FFFF))
    return out


def is_letter(cp):
    return unicodedata.category(chr(cp))[0] == "L"


def is_number(cp):
    return unicodedata.category(chr(cp))[0] == "N"


def find_pre_tokenizer(d):
    """Returns (pattern_id, flags). Refuses anything not understood."""
    # Older tokenizer.json files (gpt2's among them) omit model.type and
    # are implicitly BPE. Inferring it from the presence of merges is safe;
    # crashing with a KeyError, as this did, is not a refusal, it is a bug.
    mtype = d["model"].get("type")
    if mtype is None:
        mtype = "BPE" if "merges" in d["model"] else "unknown"
    if mtype != "BPE":
        raise SystemExit(f"model type {mtype!r} is not BPE")
    if d.get("normalizer"):
        raise SystemExit(
            "this tokenizer has a normalizer "
            f"({json.dumps(d['normalizer'])[:120]}); the C tokenizer "
            "implements none, and applying the wrong normalization silently "
            "changes tokenization. Refusing.")

    pts = d.get("pre_tokenizer") or {}
    seq = pts.get("pretokenizers", [pts]) if pts.get("type") == "Sequence" else [pts]

    pattern = None
    flags = 0
    for pt in seq:
        t = pt.get("type")
        if t == "Split":
            rx = (pt.get("pattern") or {}).get("Regex")
            if rx is None:
                raise SystemExit(f"Split pre-tokenizer without a Regex: {pt}")
            if rx.replace("\\r", "\r").replace("\\n", "\n") == \
               CL100K_RE.replace("\\r", "\r").replace("\\n", "\n"):
                pattern = PAT_CL100K
            else:
                raise SystemExit(
                    "unrecognised split regex:\n  " + rx + "\n"
                    "The C tokenizer implements two fixed patterns "
                    "(cl100k, gpt2). Add the new one deliberately — do not "
                    "let it fall back to a nearby pattern.")
        elif t == "ByteLevel":
            if pt.get("add_prefix_space"):
                flags |= FLAG_ADD_PREFIX_SPACE
            if pt.get("use_regex", True) and pattern is None:
                pattern = PAT_GPT2
        elif t == "Digits":
            if not pt.get("individual_digits", False):
                raise SystemExit("Digits pre-tokenizer without "
                                 "individual_digits is not implemented")
            flags |= FLAG_INDIVIDUAL_DIGITS
        else:
            raise SystemExit(f"unsupported pre-tokenizer stage {t!r}")
    if pattern is None:
        raise SystemExit("no pre-tokenizer regex found")
    return pattern, flags


def resolve(args):
    if args.tokenizer_json:
        return args.tokenizer_json
    repo = "models--" + args.model.replace("/", "--")
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hits = glob.glob(os.path.join(home, "hub", repo, "snapshots", "*",
                                  "tokenizer.json"))
    if not hits:
        raise SystemExit(f"no tokenizer.json for {args.model} under {home}")
    return sorted(hits)[-1]


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokenizer-json")
    src.add_argument("--model", help="HF repo id, resolved in the local cache")
    ap.add_argument("--out", required=True, help="container directory")
    ap.add_argument("--goldens", action="store_true",
                    help="also emit tokenizer.golden from the AUTHORITATIVE "
                         "tokenizers library")
    ap.add_argument("--golden-python", default=sys.executable,
                    help="interpreter that has `tokenizers` installed")
    args = ap.parse_args()

    path = resolve(args)
    d = json.load(open(path))
    pattern, flags = find_pre_tokenizer(d)

    vocab = d["model"]["vocab"]                       # token -> id
    merges = d["model"]["merges"]
    added = d.get("added_tokens", [])
    added_ids = {a["id"] for a in added}

    # Vocab as raw bytes. Added tokens are NOT byte-level encoded — their
    # content is literal text — so they are carried separately.
    vb = {}
    for tok, tid in vocab.items():
        if tid in added_ids:
            continue
        vb[tid] = token_to_bytes(tok)

    tok2id = {v: k for k, v in vb.items()}
    mrec = []
    for m in merges:
        left, right = (m if isinstance(m, list) else m.split(" "))
        lb, rb = token_to_bytes(left), token_to_bytes(right)
        if lb not in tok2id or rb not in tok2id or (lb + rb) not in tok2id:
            continue                                   # unreachable merge
        mrec.append((tok2id[lb], tok2id[rb], tok2id[lb + rb]))

    letters = class_ranges(is_letter)
    numbers = class_ranges(is_number)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "tokenizer.fct")
    with open(out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", VERSION, flags, pattern, len(vb),
                            len(mrec), len(added), len(letters), len(numbers)))
        for tid, b in sorted(vb.items()):
            f.write(struct.pack("<IH", tid, len(b)))
            f.write(b)
        for l, r, res in mrec:
            f.write(struct.pack("<3I", l, r, res))
        for a in added:
            b = a["content"].encode("utf-8")
            f.write(struct.pack("<IBH", a["id"], 1 if a.get("special") else 0,
                                len(b)))
            f.write(b)
        for lo, hi in letters:
            f.write(struct.pack("<2I", lo, hi))
        for lo, hi in numbers:
            f.write(struct.pack("<2I", lo, hi))

    print(f"wrote {out}: {len(vb)} vocab, {len(mrec)} merges, "
          f"{len(added)} added, pattern="
          f"{'cl100k' if pattern == PAT_CL100K else 'gpt2'}, flags={flags}, "
          f"{len(letters)}+{len(numbers)} unicode ranges, "
          f"{os.path.getsize(out)/1024:.0f} KiB")

    if args.goldens:
        emit_goldens(path, args.out, args.golden_python)


GOLDEN_TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    # contractions, the (?i:) branch
    "It's Bob's; THEY'RE here, we've won, I'm fine, you'll see, he'd go.",
    # digit grouping: cl100k takes at most 3 at a time
    "1 12 123 1234 12345 007 3.14159 1,000,000",
    # whitespace runs, the \\s+(?!\\S) branch and trailing space
    "a  b   c    d",
    "trailing spaces   ",
    "\ttab\tseparated\t",
    # newlines, the \\s*[\\r\\n]+ branch
    "line one\nline two\n\n\nline three\r\nwindows",
    "   \n   leading whitespace then newline",
    # punctuation runs
    "!!!???...---===+++",
    "func(a, b) { return a<=b ? a : b; }  // comment",
    # unicode: letters and numbers outside ASCII
    "naïve café résumé Ĳsselmeer",
    "Ελληνικά Русский עברית العربية",
    "日本語のテキストです。中文文本。한국어",
    "Ⅷ ٣٤٥ ½ ² ①",
    # emoji / astral plane
    "emoji 🙂🚀👨‍👩‍👧‍👦 done",
    # mixed and adversarial
    "MixedCASE_with_123numbers and-dashes",
    "",
    " ",
    "\n",
    "a",
    "日",
    "🙂",
    "x" * 200,
    "the " * 50,
]

def random_texts(n=600, seed=20260816):
    """Deterministic fuzz over the pre-tokenizer's decision boundaries.

    25 handpicked cases prove the happy paths. What actually breaks a
    pre-tokenizer is the seams: a digit run crossing the 3-cap, whitespace
    immediately before end-of-string vs before a word, a CR/LF buried in a
    punctuation run, a script change mid-word. So most of this alphabet is
    boundary material rather than prose."""
    import random
    r = random.Random(seed)
    pools = [
        "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "0123456789", "0123456789", "   ", " \t", "\n\r", " \n",
        ".,;:!?'\"", "()[]{}<>", "+-*/=_|@#$%^&~`",
        # apostrophes on their own: the contraction branch is the one place
        # cl100k is case-insensitive, so it needs its own pressure
        "'", "'st'd've'll're'm",
        "àéîõüñçß", "αβγδεζηθ", "абвгдежз", "אבגדהוז", "ابتثجحخ",
        "日本語中文한국어", "🙂🚀✨🔥", "ⅠⅡⅢ½²①٣٤",
    ]
    out = []
    for _ in range(n):
        k = r.randint(1, 14)
        s = "".join(r.choice(r.choice(pools)) for _ in range(r.randint(1, 12)))
        for _ in range(k):
            s += "".join(r.choice(r.choice(pools)) for _ in range(r.randint(1, 8)))
        out.append(s)
    # Explicit boundary cases the fuzz might not reach on its own.
    for base in ("a", " a", "1", " 1", ".", " .", "\n", " \n", "\r\n"):
        for rep in (1, 2, 3, 4, 5):
            out.append(base * rep)
            out.append(base * rep + "x")
            out.append("x" + base * rep)
    return out


GOLDEN_SCRIPT = r'''
import json, sys
from tokenizers import Tokenizer
tk = Tokenizer.from_file(sys.argv[1])
texts = json.load(open(sys.argv[2]))
out = []
for t in texts:
    out.append({"text": t, "ids": tk.encode(t, add_special_tokens=False).ids})
json.dump(out, open(sys.argv[3], "w"))
print(len(out))
'''


def emit_goldens(tok_json, outdir, py):
    """Goldens from the real library, or a loud failure. Never a fallback."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "gen.py")
        tp = os.path.join(td, "texts.json")
        jp = os.path.join(td, "out.json")
        open(sp, "w").write(GOLDEN_SCRIPT)
        json.dump(GOLDEN_TEXTS + random_texts(), open(tp, "w"))
        r = subprocess.run([py, sp, tok_json, tp, jp],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(
                "could not generate goldens with the authoritative "
                f"tokenizers library using {py}:\n{r.stderr.strip()}\n"
                "Install it (python3 -m venv V && V/bin/pip install "
                "tokenizers) and pass --golden-python V/bin/python. "
                "Goldens from anything else would only prove the same "
                "mistake was made twice.")
        cases = json.load(open(jp))

    dst = os.path.join(outdir, "tokenizer.golden")
    with open(dst, "w") as f:
        f.write("# GENERATED by tools/ptq/make_tokenizer.py from the "
                "authoritative `tokenizers` library. Do not edit.\n")
        f.write(f"# source: {tok_json}\n")
        for c in cases:
            f.write(json.dumps(c["text"]) + "\t" +
                    " ".join(str(i) for i in c["ids"]) + "\n")
    print(f"wrote {dst}: {len(cases)} golden cases from the real tokenizer")


if __name__ == "__main__":
    main()

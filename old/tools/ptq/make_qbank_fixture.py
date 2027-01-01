#!/usr/bin/env python3
"""Build the Q-BANK-1 token fixture for dense-model.

Reproduces Chris Hay's quality-bank tokenization EXACTLY (his harness:
larql bench/prompts/quality-bank-1/run_bank.py) so fcs containers can be
scored against his already-measured NVFP4 ground truth
(larql-feldspar sources/qbank_ground_truth.csv) on the same token
streams. Protocol, pinned empirically 2026-09-05 (ingest disposition
"quantization-insights-for-feldspar.md"):

  - prompts: quality-bank-1 (69 prompts, frozen 2026-08-23; vendored
    below, byte-identical to larql-feldspar sources/prompts.json)
  - tokenizer: STOCK example-org/dense-model tokenizer.json via the
    fast path (tokenizers.Tokenizer.from_file → cl100k pre-tokenizer
    regex). His own diagnosis calls this regex a packaging bug vs the
    slow GPT2 path — but the bank was MEASURED through it, and the
    comparison is quantized-vs-reference on the same ids, so the same
    ids are the parity requirement. Verified: the GPT2-regex variant
    gives 1745 positions, the stock fast path 1622 = his sweep total.
  - per-prompt truncation to 96 ids (solved from his longform category
    total: limits 80..140 scanned, only 96 reproduces 568), drop
    prompts with < 3 ids (none dropped: 69/69 kept).

The build REFUSES to write unless the result matches his recorded
totals exactly — 1622 positions and every per-category total
(arithmetic 158, code 270, factual 204, longform 568, prose 142,
structured 195, uncertain 85). Parity is asserted, never assumed.

Usage:
  python3 make_qbank_fixture.py <prompts.json> <tokenizer.json> <out.json>
"""
import hashlib
import json
import sys

LIMIT = 96
MIN_IDS = 3
EXPECT_TOTAL = 1622
EXPECT_BY_CAT = {"arithmetic": 158, "code": 270, "factual": 204,
                 "longform": 568, "prose": 142, "structured": 195,
                 "uncertain": 85}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(prompts_path, tokenizer_path, out_path):
    from tokenizers import Tokenizer
    bank = json.load(open(prompts_path))
    assert bank["bank"] == "quality-bank-1", bank.get("bank")
    tk = Tokenizer.from_file(tokenizer_path)
    entries, by_cat = [], {}
    for p in bank["prompts"]:
        ids = tk.encode(p["text"]).ids[:LIMIT]
        if len(ids) < MIN_IDS:
            continue
        entries.append({"id": p["id"], "category": p["category"],
                        "ids": ids})
        by_cat[p["category"]] = by_cat.get(p["category"], 0) + len(ids)
    total = sum(len(e["ids"]) for e in entries)
    assert total == EXPECT_TOTAL, f"parity FAILED: {total} != {EXPECT_TOTAL}"
    assert by_cat == EXPECT_BY_CAT, f"parity FAILED per category: {by_cat}"
    out = {
        "bank": "quality-bank-1",
        "model": "example-org/dense-model",
        "protocol": {"limit": LIMIT, "min_ids": MIN_IDS,
                     "tokenizer": "stock tokenizer.json fast path (cl100k regex)",
                     "positions": total, "by_category": by_cat},
        "provenance": {
            "prompts_sha256": sha(prompts_path),
            "tokenizer_sha256": sha(tokenizer_path),
            # Hub revision pin (peer review F4): the snapshot both the
            # tokenizer above and the scorer's model load are pinned to.
            "model_revision": "c0650403e44e78ec0262dab1c90914c65b196c4e",
            "built": "2026-09-05",
            "ground_truth": "larql-feldspar sources/qbank_ground_truth.csv",
        },
        "entries": entries,
    }
    json.dump(out, open(out_path, "w"))
    print(f"wrote {out_path}: {len(entries)} entries, {total} positions "
          f"(parity vs Hay's sweep PASSED)")


if __name__ == "__main__":
    main(*sys.argv[1:4])

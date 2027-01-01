"""The fp-attention write gate (David's order, 2026-09-06 — after the
second silent fp-attention incident): nobody writes, expands, or
alters floating-point code near attention in the SERVING tree
(runtime/) without the registry being updated, and the registry's
header says whose word each kind of update takes (additions: David's,
explicitly; shrink-toward-exact: keeper re-pin).

Mechanism: for every C/Rust source under runtime/, the set of lines
carrying fp tokens within 40 lines of an attention identifier is
fingerprinted. spec/fp-attention.grants pins each file's fingerprint
with a status (granted = grandfathered inventory, audit owed;
condemned = known fp attention pending removal, frozen). A file whose
fp-near-attention region appears, grows, shrinks, or changes fails
this test until the registry moves with it — so the change is loud
and attributable, never quiet.

The project rule this enforces: "No floating point or runtime
snapping without David's explicit permission — stop and present the
exact-algebra route" (CLAUDE.md, working habits).
"""
import hashlib
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
GRANTS = os.path.join(ROOT, "spec", "fp-attention.grants")

ATTN = re.compile(r"attn|attention|softmax|\bqk\b|kv_cache|kvcache", re.I)
FPC = re.compile(r"\b(float|double)\b|_ps\b|\bexpf\b|\bexp2f\b|\bpowf\b")
FPR = re.compile(r"\bf32\b|\bf64\b")
WINDOW = 40
COMMENT = re.compile(r"^\s*(//|/\*|\*|#)")


def fingerprint(path):
    """Comment lines are excluded on BOTH sides: comments cannot compute,
    and a write gate that trips on doc edits teaches people to stop
    writing docs (verified false-positive class: profile.rs's boundary
    doc comment + phase-timer display conversions, 2026-09-06)."""
    lines = open(path, errors="ignore").read().split("\n")
    fp = FPR if path.endswith(".rs") else FPC   # .cu/.cuh use the C tokens (+__expf etc. via expf match)
    attn = [i for i, l in enumerate(lines)
            if ATTN.search(l) and not COMMENT.match(l)]
    if not attn:
        return None
    marks = set()
    for i in attn:
        for j in range(max(0, i - WINDOW), min(len(lines), i + WINDOW + 1)):
            if fp.search(lines[j]) and not COMMENT.match(lines[j]):
                marks.add(lines[j].strip())
    if not marks:
        return None
    return hashlib.sha256("\n".join(sorted(marks)).encode()).hexdigest()[:16]


def load_grants():
    rows = {}
    for line in open(GRANTS, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        path, fpr, status, note = line.rstrip("\n").split("\t", 3)
        rows[path] = (fpr, status, note)
    return rows


def test_fp_attention_gate():
    grants = load_grants()
    failures = []
    seen = set()
    for dp, dn, fn in os.walk(os.path.join(ROOT, "runtime")):
        for f in sorted(fn):
            if os.path.splitext(f)[1] not in (".c", ".h", ".rs", ".cu", ".cuh"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, ROOT)
            h = fingerprint(p)
            if h is None:
                if rel in grants:
                    failures.append(
                        f"{rel}: registry entry is STALE (no fp-near-attention "
                        f"region remains) — keeper removes the row")
                continue
            seen.add(rel)
            if rel not in grants:
                failures.append(
                    f"{rel}: NEW fp-near-attention region with no registry row. "
                    f"STOP: floating point near attention in the serving tree "
                    f"requires David's explicit permission (project rule). "
                    f"Present the exact-algebra route instead; if David grants "
                    f"fp, add the row citing his words + date.")
                continue
            pinned, status, note = grants[rel]
            if h != pinned:
                failures.append(
                    f"{rel}: fp-near-attention region CHANGED (pinned {pinned}, "
                    f"now {h}; status {status}). Expansion requires David's "
                    f"word; a shrink toward the exact line is keeper-re-pinned "
                    f"with the port cited. Registry: spec/fp-attention.grants")
    for rel in grants:
        if rel not in seen and os.path.exists(os.path.join(ROOT, rel)):
            continue
        if not os.path.exists(os.path.join(ROOT, rel)):
            failures.append(f"{rel}: registry row for a file that no longer "
                            f"exists — keeper removes the row")
    if failures:
        pytest.fail("fp-attention gate:\n" + "\n".join(failures))


def test_condemned_rows_carry_removal_note():
    for path, (fpr, status, note) in load_grants().items():
        if status == "condemned":
            assert "owed" in note or "removal" in note, \
                f"{path}: condemned without a removal/port-owed note"
        else:
            assert status == "granted", f"{path}: unknown status {status!r}"

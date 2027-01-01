"""Claims lint (2026-08-22, David): prose may not outrun declarations.

Two sessions independently published records claiming stronger attention /
multiplier-free scope than the artifacts' own X1 declarations (codes
5/5/5/0 = fp32 QK/AV/KV, MF false). The X1 machinery makes false
declarations unwritable; this lint closes the remaining gap — PROSE.

Rule: in LIVING record files (experiments/main/**/*.md, docs/*.md;
normative spec/ and preserved docs/history/ excluded), every line
containing a STRONG-CLAIM phrase must carry one of:

  [X1: qk/av/kv/mf=<a>/<b>/<c>/<d> <container-path>]
      — the claim's basis, stated as the declaration codes it relies on
        (fspec3.conformance.ATTN_PATHS indices + derived MF flag). The
        lint verifies the CLAIM is consistent with the STATED codes:
        multiplier-free/in-codec-attention claims require on-codebook or
        exact codes on all three axes and mf=1. The path makes the tag
        auditable against the artifact in one grep — a falsifiable
        single-line statement instead of diffuse prose.
  [job <digits>]
      — for "engine-verified"/"suites green" style claims: the LSF job
        whose log is the evidence.
  [claim-exempt: <reason>]
      — historical quotes, corrections DISCUSSING an overclaim, negative
        statements. The reason is mandatory and greppable.

Untagged strong-claim lines FAIL. The lint is hermetic (no cluster
access): it checks prose-vs-tag consistency; tag-vs-artifact truth is a
one-command cluster audit (grep '^attn' <path>/manifest.tsv).
"""
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# Phrases whose PRESENCE asserts strong scope (case-insensitive).
STRONG = [
    r"multiplier[-_ ]free",
    r"mult[-_ ]free",
    r"attention[^.\n]{0,40}in[- ]codec",
    r"in[- ]codec[^.\n]{0,40}attention",
    r"attention[^.\n]{0,40}in[- ]profile",
    r"in[- ]profile[^.\n]{0,40}attention",
    r"all (?:three )?(?:axes )?on[- ]codebook",
    r"engine[- ]verified",
    r"suites? green",
]
STRONG_RE = re.compile("|".join(f"(?:{p})" for p in STRONG), re.IGNORECASE)

# The repo/product NAME contains the phrase; strip it before matching.
NAME_RE = re.compile(r"feldspar[-_ ]multiplier[-_ ]free", re.IGNORECASE)

# The SAFE direction — prose asserting LESS than or equal to declarations —
# needs no tag. Stereotyped negations in this repo's records:
NEGATION_RE = re.compile(
    r"covers nothing|does not cover|not cover|forfeits|=\s*no\b|"
    r"=\s*false|multiplier_free\s*=\s*FALSE|mf\s*=\s*0|weights[- ]only|"
    r"no row below claims|off[- ]format|NOT below fp|claim does not|"
    r"claim is not made|not claimed|not made for|is NOT made",
    re.IGNORECASE)

X1_TAG = re.compile(
    r"\[X1:\s*qk/av/kv/mf=(\d+)/(\d+)/(\d+)/(\d+)\s+(\S+)\s*\]")
JOB_TAG = re.compile(r"\[job\s+\d{4,}\]", re.IGNORECASE)
EXEMPT_TAG = re.compile(r"\[claim-exempt:\s*[^\]]{4,}\]")

# ATTN_PATHS indices that support a strong (in-codec / MF) claim
ON_CODEBOOK_OK = {1}          # "on-codebook"
try:  # prefer the real vocabulary when importable
    from fspec3.conformance import ATTN_PATHS
    ON_CODEBOOK_OK = {i for i, n in enumerate(ATTN_PATHS)
                      if n in ("on-codebook", "exact")}
except Exception:
    pass

MF_WORD = re.compile(r"multiplier|mult[-_ ]free", re.IGNORECASE)
ENGINE_WORD = re.compile(r"engine[- ]verified|suites? green", re.IGNORECASE)


# v1 SCOPE (explicit, 2026-08-22): the lint is mandatory for LIVE records —
# experiments/main/ excluding archive/. The pre-lint corpus (docs/ doctrine,
# experiments/main/archive/, docs/history/) contains years of claims nobody
# can retroactively verify; excluding it is a DOCUMENTED DEBT, not an
# endorsement — anything quoted OUT of that corpus into a live record
# becomes lintable at the quote site. Widen the scope as files are audited.
def living_record_files():
    out = []
    base = os.path.join(ROOT, "experiments", "main")
    for dirpath, dirnames, filenames in os.walk(base):
        if "archive" in dirnames:
            dirnames.remove("archive")
        for f in filenames:
            if f.endswith(".md"):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


# Files exempt as a WHOLE, with reasons (2026-08-22): other sessions' dirs
# are read-only to this session (cross-session policy: integrate via main;
# their sessions tag their own files), and the shared append-only logs
# predate the lint. Every entry is DEBT: remove entries as owners audit.
PRE_LINT_FILES = {
    "experiments/main/notebook.md": "shared append-only log, pre-lint",
    "experiments/main/tldr.md": "shared status log, pre-lint",
    "experiments/main/outlier-survey-001-mup-outliers/": "other session's dir (read-only)",
    "experiments/main/talk-session-001-embed-rate-class/": "other session's dir (read-only)",
    "experiments/main/spec-v3-positional-007-qat-incodec/": "other session's dir (read-only)",
    "experiments/main/snug-plotting-lerdorf-003-h100-int-gemv/": "other session's dir (read-only; 1 untagged claim flagged for its owner 2026-08-22)",
    "experiments/main/snug-plotting-lerdorf-002-engine-metal-rates/": "other session's dir (read-only); 1 pathless speed figure flagged for its owner 2026-08-25",
    "experiments/main/spec-v3-positional-001-ptq-serving-curve/": "legacy line's record, pre-dates path-tagging (2026-08-25)",
}


def _pre_lint(rel):
    return any(rel == k or rel.startswith(k) for k in PRE_LINT_FILES)


def test_prose_never_outruns_declarations():
    failures = []
    for path in living_record_files():
        rel = os.path.relpath(path, ROOT)
        if _pre_lint(rel):
            continue
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                stripped = NAME_RE.sub("", line)
                if not STRONG_RE.search(stripped):
                    continue
                if NEGATION_RE.search(stripped):
                    continue
                if EXEMPT_TAG.search(line):
                    continue
                if ENGINE_WORD.search(line) and JOB_TAG.search(line):
                    continue
                m = X1_TAG.search(line)
                if m:
                    qk, av, kv, mf = (int(m.group(i)) for i in range(1, 5))
                    if MF_WORD.search(line) or "codec" in line.lower() \
                            or "profile" in line.lower():
                        ok = (qk in ON_CODEBOOK_OK and av in ON_CODEBOOK_OK
                              and kv in ON_CODEBOOK_OK and mf == 1)
                        if not ok:
                            failures.append(
                                f"{rel}:{lineno}: strong claim with "
                                f"non-supporting X1 codes {qk}/{av}/{kv}/{mf}")
                    continue
                failures.append(f"{rel}:{lineno}: untagged strong claim: "
                                f"{line.strip()[:100]!r}")
    if failures:
        pytest.fail(
            "prose outruns declarations (tag each line with "
            "[X1: qk/av/kv/mf=a/b/c/d <path>], [job NNNNN], or "
            "[claim-exempt: reason]):\n" + "\n".join(failures))


# v4.9 (2026-08-25): a numeric serve-rate without its serving path is
# the residency-silence failure class (the undeclared materialized-
# decoded cache). Any figure like "0.62 tok/s" in the living record
# must name its path: [path: current-dq|coded-direct|mf-ladder|...]
# (or carry [claim-exempt: ...]).
TOKS_RE = re.compile(r"\d\s*tok(?:en)?s?/s")
PATH_TAG = re.compile(r"\[path: [a-z0-9-]+")


def test_speed_figures_name_their_path():
    failures = []
    for path in living_record_files():
        rel = os.path.relpath(path, ROOT)
        if _pre_lint(rel):
            continue
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not TOKS_RE.search(line):
                    continue
                if PATH_TAG.search(line) or EXEMPT_TAG.search(line):
                    continue
                failures.append(f"{rel}:{lineno}: speed figure without [path: ...] tag")
    assert not failures, "\n".join(failures)

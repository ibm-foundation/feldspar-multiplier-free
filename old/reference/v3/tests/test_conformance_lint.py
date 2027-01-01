"""Repo lint: every v3 engine directory must carry a typed, honest
attention declaration. This test is the enforcement half of the v2
lesson — non-conforming attention paths must fail the suite, not wait
to be noticed in a README.
"""
import os
import re

import pytest

from fspec3.conformance import AttnTreatment, ATTN_NONE, attn_from_codes

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    "..", "..", ".."))
ENGINES = os.path.join(REPO, "runtime", "engines")


CMAP = os.path.join(REPO, "spec", "conformance.map")
CURRENT_MAJOR = "4"


def _current_line_engine_dirs():
    """Engine directories that conformance.map places on the CURRENT codec
    major.

    This used to key off "the directory contains a file named fcs_*",
    which is a fact about naming, not about conformance — and it meant
    the lint covered exactly one engine while smollm-v3 and mup,
    both on the same line, were never checked at all. Keying off the
    DECLARED version instead means a new current-line engine is linted
    the moment it is annotated, which is the same commit that makes it
    real (CLAUDE.md: a new dir is not done until it is annotated).
    """
    out = []
    for line in open(CMAP):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        path, ver = line.split("\t")[:2]
        if not path.startswith("runtime/engines/"):
            continue
        if ver.split(".")[0] != CURRENT_MAJOR:
            continue
        d = os.path.join(REPO, path)
        if os.path.isdir(d):
            out.append(d)
    return out


def _decl_blocks(d):
    """All fcs_attn_conformance initializer blocks in a directory's C."""
    blocks = []
    for f in os.listdir(d):
        if not (f.endswith(".c") or f.endswith(".h")):
            continue
        src = open(os.path.join(d, f)).read()
        for m in re.finditer(
                r"fcs_attn_conformance\s+\w+\s*=\s*\{(.*?)\};",
                src, re.S):
            blocks.append(m.group(1))
    return blocks


def test_scan_is_not_vacuous():
    dirs = _current_line_engine_dirs()
    names = {os.path.basename(d) for d in dirs}
    assert names, "no current-line engines found in conformance.map"
    # Named explicitly so that deleting or misannotating an engine fails
    # here rather than quietly shrinking the lint's coverage to nothing.
    assert {"codec-vehicle", "llama", "mup"} <= names, \
        f"expected current-line engines missing from the scan: {names}"


@pytest.mark.parametrize("d", _current_line_engine_dirs(),
                         ids=lambda d: os.path.basename(d))
def test_current_line_engine_declares_attention(d):
    blocks = _decl_blocks(d)
    assert blocks, (f"{os.path.basename(d)} is annotated on the current "
                    f"codec major but has no fcs_attn_conformance "
                    f"definition — engines MUST declare their attention "
                    f"treatment typed, not in prose. See "
                    f"runtime/codec/fcs_conformance.h.")
    for b in blocks:
        assert "TODO" not in b and "FIXME" not in b
        # snapped axes require a non-empty quality-cost note
        if "FS3_ATTN_SNAPPED" in b:
            m = re.search(r'\.note\s*=\s*"(.*?)"', b, re.S)
            assert m and m.group(1).strip(), \
                "snapped attention path declared without a cost note"
        # mf_covers_attn = 1 only if all three axes are on-codebook
        m = re.search(r"\.mf_covers_attn\s*=\s*1", b)
        if m:
            assert b.count("FS3_ATTN_ON_CODEBOOK") >= 3, \
                "mf_covers_attn=1 with a non-on-codebook axis"


# --- "not implemented" must be an assertion, not a habit --------------
#
# What this catches, from the record: coded attention IS implemented and
# measured in this tree — engines/moe-swa-v1 (FS_ATTN=coded, exact spec 7.5
# QK over a coded KV cache, arms with measured costs),
# runtime/kernels/feldspar/feldspar_attn.c, runtime/tests/test_qk_exact.c,
# tools/attn/attn_incodec.py — and the v4 engine line nonetheless declared
# "attention on the codebook is NOT implemented" across several design
# docs and conformance records. Nobody was lying. Nobody looked, and
# nothing made them.
#
# So an engine may declare an attention axis however it likes, but a
# non-on-codebook axis must SAY WHAT IT IS DECLINING: a repo path to the
# implementation it is not using, or the token NO-CODED-IMPL asserting
# none exists. A false "not implemented" then fails the suite instead of
# propagating into four documents.
NOT_CODED = ("FS3_ATTN_FP32", "FS3_ATTN_FP16", "FS3_ATTN_INT8",
             "FS3_ATTN_DEQUANT", "FS3_ATTN_SNAPPED")
NO_IMPL_TOKEN = "NO-CODED-IMPL"


def _note_of(block):
    """The .note initialiser, joining adjacent string literals."""
    m = re.search(r'\.note\s*=\s*((?:\s*"(?:[^"\\]|\\.)*")+)', block, re.S)
    if not m:
        return None
    return "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)))


@pytest.mark.parametrize("d", _current_line_engine_dirs(),
                         ids=lambda d: os.path.basename(d))
def test_uncoded_attention_names_what_it_declines(d):
    name = os.path.basename(d)
    for b in _decl_blocks(d):
        if not any(tok in b for tok in NOT_CODED):
            continue
        note = _note_of(b)
        assert note, (
            "%s declares a non-on-codebook attention axis with an empty "
            ".note. State what coded implementation you are declining: a "
            "repo path to it, or %s if there genuinely is none. Coded "
            "attention EXISTS here (runtime/engines/moe-swa-v1 FS_ATTN=coded, "
            "runtime/kernels/feldspar/feldspar_attn.c, "
            "tools/attn/attn_incodec.py) — an unexplained fp32 declaration "
            "is how that gets forgotten again." % (name, NO_IMPL_TOKEN))
        if NO_IMPL_TOKEN in note:
            continue
        cited = [w.strip('".,;()') for w in note.split()
                 if "/" in w and not w.startswith("http")]
        existing = [c for c in cited
                    if os.path.exists(os.path.join(REPO, c))]
        assert existing, (
            "%s: .note cites no EXISTING repo path and does not say %s. "
            "Cited: %s. Name the implementation being declined, so the "
            "next reader finds it instead of concluding it was never "
            "written." % (name, NO_IMPL_TOKEN, cited or "nothing"))


def test_typed_vocabulary_is_closed():
    with pytest.raises(ValueError):
        AttnTreatment("exact-ish", "none", "none", False)
    with pytest.raises(ValueError):
        AttnTreatment("snapped", "none", "none", False)   # no cost note
    with pytest.raises(ValueError):
        # dequant forfeits the multiplier-free-attention claim, always
        AttnTreatment("dequant", "dequant", "fp16", True)
    ok = AttnTreatment("snapped", "none", "none", False,
                       "costs +0.31 nats on the pilot; knob, not default")
    assert "snapped" in ok.describe()
    assert attn_from_codes(*ATTN_NONE.codes(), ATTN_NONE.note) == ATTN_NONE


def test_mf_claim_is_derived_not_asserted():
    good = AttnTreatment("on-codebook", "on-codebook", "on-codebook", True)
    assert good.mf_covers_attn
    with pytest.raises(ValueError):
        AttnTreatment("on-codebook", "on-codebook", "int8", True)

"""X1 re-declaration at QAT serialize time: codes preserved, note rewritten
(2026-09-15 — every chain container had carried the PTQ record's note)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "reference", "v3"))
from fspec3.conformance import AttnTreatment, attn_from_codes


def _redeclare():
    src = open(os.path.join(os.path.dirname(__file__), "..", "qat_incodec.py")).read()
    start = src.index("MIRROR_EVAL_PATH = "); end = src.index("def serialize(")
    ns = {}
    exec(src[start:end], ns)           # the helper is pure; importing qat_incodec needs torch + env
    return ns["qat_attn_redeclare"], ns["MIRROR_EVAL_PATH"]


def test_codes_kept_note_rewritten_one_line():
    fn, mirror = _redeclare()
    parent = attn_from_codes(5, 5, 5, 0, "PTQ record seq=1 damp=mean: attn fp32 torch;\tweights coded")
    out = fn(parent, "d9r6-step1700", 1700, mirror)
    assert out.codes() == parent.codes() == (5, 5, 5, 0)
    assert out.note.startswith("QAT d9r6-step1700 step 1700:")
    assert fn(parent, "d9r6-step1700", "", mirror).note.startswith("QAT d9r6-step1700: ")
    assert mirror in out.note and "parent: PTQ record seq=1" in out.note
    assert "\t" not in out.note and "\n" not in out.note
    assert isinstance(out, AttnTreatment)


def test_mf_and_snapped_invariants_survive():
    fn, mirror = _redeclare()
    parent = attn_from_codes(1, 1, 1, 1, "on-codebook attention")
    out = fn(parent, "t", 3, mirror)
    assert out.mf_covers_attn is True and out.codes()[:3] == (1, 1, 1)


def test_note_bounded_to_stream_header_limit():
    fn, mirror = _redeclare()
    parent = attn_from_codes(5, 5, 5, 0, "P" * 600)
    out = fn(parent, "comb-r35e-1789378605-chain-depth-6-step12345", 12345, mirror)
    assert len(out.note.encode()) <= 255
    assert out.note.startswith("QAT comb-r35e-1789378605-chain-depth-6-step12345 step 12345:")
    assert "parent: PPP" in out.note

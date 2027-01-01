"""Typed attention-treatment declaration (working conventions rules 2+3,
the hard-earned v2 lessons, made structural for the v3 line).

v2 pain: attention treatment was a free-text conformance string, so vague
or missing declarations could slip in and non-conforming paths sprang up
silently. v3 countermeasures, in force from the first commit:

1. The vocabulary is CLOSED — a path is one of ATTN_PATHS, nothing else.
   There is no way to write "mostly exact" or leave a TODO.
2. Snapping is representable but never quiet: any "snapped" path REQUIRES
   a non-empty quality-cost note (rule 2: labeled LOUDLY, at the point of
   quoting, with its cost).
3. The multiplier-free-covers-attention claim is DERIVED, not asserted:
   it can only be True when QK, AV, and KV-cache are all on-codebook.
   Every other combination forces False at construction time.
4. Every .fs3 container carries one of these records in its header
   (stream.py): a checkpoint without an attention declaration cannot be
   serialized, so it cannot exist, so it cannot be benchmarked.

This is container/tooling-level machinery, not codec-normative (spec
v3.0 defines the weight codec; attention treatment is an engine/vehicle
property). Registered as X1 in docs/implementations.md.
"""
from dataclasses import dataclass

# Closed vocabulary for the three attention axes. "none" = no such path
# exists in the artifact (e.g. a single weight matrix, or a kernel-only
# build); it is an explicit statement, not a default.
# "exact" (2026-08-17): the EXACT model — values are certified dyadic
# intervals (exact accumulator + exact tail bound; beta-adic Hurwitz
# strings), no placement, no snap; strongest correctness class, and it
# FORFEITS the multiplier-free claim (big-integer multiplies everywhere).
ATTN_PATHS = ("none", "on-codebook", "dequant", "int8", "fp16", "fp32",
              "snapped", "exact")
_CODES = {name: i for i, name in enumerate(ATTN_PATHS)}


@dataclass(frozen=True)
class AttnTreatment:
    qk_path: str        # Q·K^T operand path
    av_path: str        # attention-weights · V path
    kv_cache: str       # stored KV format
    mf_covers_attn: bool
    note: str = ""      # REQUIRED (quality cost) if any path is "snapped"

    def __post_init__(self):
        for field in (self.qk_path, self.av_path, self.kv_cache):
            if field not in ATTN_PATHS:
                raise ValueError(f"attention path {field!r} not in closed "
                                 f"vocabulary {ATTN_PATHS}")
        snapped = "snapped" in (self.qk_path, self.av_path, self.kv_cache)
        if snapped and not self.note.strip():
            raise ValueError("snapped attention path declared without a "
                             "quality-cost note; snapping is never quiet")
        all_oncode = {self.qk_path, self.av_path, self.kv_cache} == \
            {"on-codebook"}
        if self.mf_covers_attn and not all_oncode:
            raise ValueError("multiplier_free cannot cover attention "
                             "unless QK, AV, and KV-cache are all "
                             "on-codebook")

    def codes(self):
        return (_CODES[self.qk_path], _CODES[self.av_path],
                _CODES[self.kv_cache], int(self.mf_covers_attn))

    def describe(self):
        s = (f"attn: QK={self.qk_path} AV={self.av_path} "
             f"KV={self.kv_cache} mf_covers_attn={self.mf_covers_attn}")
        return s + (f" [{self.note}]" if self.note else "")


def attn_from_codes(qk, av, kv, mf, note=""):
    return AttnTreatment(ATTN_PATHS[qk], ATTN_PATHS[av], ATTN_PATHS[kv],
                         bool(mf), note)


# The one legitimate declaration for artifacts with no attention tensors.
ATTN_NONE = AttnTreatment("none", "none", "none", False,
                          "no attention tensors in this artifact")

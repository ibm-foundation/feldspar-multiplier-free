# §7 menu proposal: `mix12+zero` — a three-stratum book at C0−'s exact rate

v0.1, 2026-08-21. PROPOSAL, not normative: one new row for the spec §7
menu table, David's call as spec keeper.

**v0.1 CORRECTION (2026-08-21, same day — measured by prof0s, job
1061892):** the packed stream layout stores a FIXED 5-bit unit field
regardless of menu, so a menu restriction currently buys ZERO serialized
rate — prof0s (65-code menu-2 book) serialized at 2.215 bpw, identical
to full-book C0, while costing +1.107 nats (+2.743 vs +1.636). Two
consequences: (a) the rate-parity claim below is about CODE COUNT and
fixed-width cost, but realizing it in serialized bpw requires menu-aware
field widths — a stream-layout change that must ride the same spec
decision; (b) any menu experiment compared at SERIALIZED rate is
currently a pure quality downgrade. This proposal is therefore
CONTINGENT on the layout change, and prof0s's result (dense units are
load-bearing: dropping them costs 1.1 nats even with error propagation)
raises the bar: mix12's 16 dense codes (vs C0's 64) must be shown
sufficient. The C0△-vs-C0− experiment remains well-posed once the
layout realizes log2(book) widths. Nothing here is implemented in
the reference until the spec lands it (spec/reference/conformance move in
one commit per the keeper rule). Prepared during deep-rate 002 /
deep-qat 003; all numbers below are measured on
example-org/dense-model artifacts or enumerated from the v4.5
class geometry.

## Motivation (measured)

1. **The deep-tier book has a geometry hole.** C0− (97 codes, no twist)
   offers ONLY 1-sparse (axis) and 4-dense (half-unit) codewords. The
   support census over the winning deep artifact (rdprof19,
   tools/ptq/support_census.py, 915M chunks) shows chunks take middle
   strata wherever a class offers them — 2+3-sparse carry 53% of C1
   chunks, 50% of C2 — while C0−'s 388M chunks are forced to a 35%/65%
   axis/dense split. C0− holds half the chunks of the best ~2.2 bpw
   artifact and is the class the allocator collapses to below 1.9.
2. **The missing stratum exists in-spec one class up.** C0's twist bit
   generates the 2-sparse D4-root shell (twist = multiplication by a
   norm-√2 Hurwitz unit; verified from the enumerated book: axis
   (1,0,0,0) twists to (−1,−1,0,0), dense (½,½,½,½) to (0,−1,0,−1)).
   C0 menu-2 (cross8+zero) is already a 1+2-sparse book at 65 codes.
3. **No current class×menu gives all three strata below C0's 193
   codes.** That specific gap is what this row fills — at exactly C0−'s
   code count, so the comparison to C0− carries no rate confound.

## The row

    id 4:  ("mix12+zero", (0,1,2,3,4,5,6,7, 8,13,18,23), zero=True)

Units: the 8 axis units plus 4 half-units — the two orthogonal antipodal
pairs ±(1,1,1,1)/2 and ±(1,−1,1,−1)/2 (Appendix A indices 8/23 and
13/18).

**Book under C0 geometry (twist on, 4 octaves):**
2 twists × 12 units × 4 octaves + ZERO = **97 codes** — C0−'s exact count
and fixed-width cost (⌈log2 97⌉, same 6.60 b/chunk payload figure).
Strata: 32 one-sparse, 48 two-sparse, 16 four-dense, ZERO.

**Coverage:** twisted codes land on the 2-sparse root shell in
coordinate planes (0,1),(2,3) [from axis] + (0,2),(1,3) [from the dense
pairs] — 4 of 6 planes, all 12 twisted directions distinct (verified by
enumeration; no value collisions, so all 97 codes are live). The
(0,3),(1,2) planes stay uncovered at k=4; the k=8 escalation (129 codes,
7.01 b/chunk) covers all six if measurements ask for it. An equivalent
alternative covers {(0,3),(1,2)} instead — either choice yields 4/6;
none yields 6/6 at 4 dense units.

## Why this is a spec change and how small it is

Codeword sets are normative: the decoder enumerates the book from the
class+menu definition, so a new unit subset must be a §7 row — but ONLY
that. No new codewords (every point is already in the C0 enumeration),
no new class, no stream-layout change: streams already carry a per-tensor
menu id. Old artifacts are untouched; an old decoder refuses only a
stream that DECLARES menu 4 — the read-compatibility question §12
governs, decided with the version bump, not here.

## The experiment it unlocks (pre-registered shape)

- **PTQ A/B at zero rate confound:** re-run the C0− export with menu 4
  ("C0△"). Same 97-code cost; the census predicts the 2-sparse stratum
  absorbs much of the 65% dense mass and Δfp improves at the ~1.65
  payload tier. If C0△ ≤ C0− fails, the geometry-hole reading of the
  deep cliff is wrong — a clean falsifier.
- **QAT start:** if C0△ wins at PTQ, it becomes the deep start for the
  scaled-Track-T line (deep-qat 003 harness runs it unchanged — the menu
  flows through P2_MENU/P7_MENU end to end).
- Context due before the call: prof0s (job 1061892, running) prices the
  65-code 1+2-sparse book with error-propagated re-coding; tonight's QAT
  arms show how much of the deep cliff training recovers without any
  geometry change.

## Status

Awaiting David's spec call. On a yes: tex §7 table row + rebuilt PDF +
reference MENUS row + conformance/sha pins in ONE commit (keeper rule),
then the C0△ PTQ arm (1 GPU, ~1.5 h, head_rate_job pattern).

# v4.6 draft: the per-checkpoint width vector (PROGRAM RETARGET, spec side)

Draft 2026-08-23 for David's keeper decision. Implements the spec side of
the retarget (notebook entry f1f82b0): the narrow exact profile as the
serving target requires the profile's widths to be normatively
PER-CHECKPOINT. Status: DRAFT — the tex lands only via the keeper flow
(tex + rebuilt PDF + sha pins + registry + CLAUDE.md pointer, ONE
commit) on David's explicit word.

## PREMISE CORRECTED (2026-08-23, snug's code-verified mapping)

The width the retarget narrows is NOT among the declared fields: it is
`PREC = 62`, the significant-bits renorm width applied to EVERY value
after EVERY operation — a crate/module CONSTANT in both implementations
(reference profile.py:8; Rust profile.rs:42). Worse: spec v4.5 §12
normatively states activations are "never shortened... never by
rounding" — false of both implementations since they were written. The
amendment is therefore NOT a promotion of existing declarations; it is
(a) a CORRECTION of §12's central sentence — activations carry a
declared, finite significance — plus (b) the per-checkpoint width
vector, now FIVE fields: **val_width** (the renorm width; every banked
checkpoint is implicitly val_width=62), acc_width, seed_width,
exp2_width, exp2_k. Retiring the never-shortened sentence retires a
David-pinned line (2026-08-18) and changes the profile's stated
identity — the keeper decision is THIS, with the field promotion as its
mechanics. What survives untouched: exact integer arithmetic, pinned
deterministic truncations, bit-reproducibility, the fabric realization.

Default rule (for the tex, agreed with the engine side 2026-08-23): a
profile record LACKING val_width normatively declares val_width=62 —
every banked v4.5 container is well-formed under v4.6 unchanged, and
the read-path (engine parameterization in progress on snug's branch)
implements exactly this default. Implementation constraints (2P<127 for
the i128 multiply; val_width+guard<=95 wide-kernel capacity) are ENGINE
facts for fc_conformance declarations, not spec bounds. Serving
checkpoints take the width from their own declaration only; instrument
overrides for sweeps are loudly labeled as candidate-model evaluations.

Sweep declaration (snug, code-verified): arms vary val_width in
{15,24,30,40}; (acc_width, seed_width, exp2_width, exp2_k) fixed at the
banked (48,16,40,64); referee = val_width 62. acc_width=48 remains
binding as the underflow floor even below 48 significant bits.

## What already exists (context; the four declared fields)

Every exact-profile container already declares, in its arch.json profile
block: `acc_width` (the accumulator width W of §13-§14's pinned
procedures; 48 in the banked 3B artifacts), `seed_width` (Newton seed
table width, 16), `exp2_width` (pinned exp2 constant width, 40),
`exp2_k` (number of pinned constants, 64). The v4.5 text says "the
declared accumulator width" eleven times without naming the declaring
authority. The generating reference and engine already read these
fields.

## Normative changes (three short insertions to §12)

1. **The width vector is part of the model definition.** A profile
   checkpoint MUST declare W = (acc_width, seed_width, exp2_width,
   exp2_k) in its profile record; the pinned procedures of §13-§15 are
   evaluated at exactly these widths. Two checkpoints identical except
   in W are DIFFERENT MODELS (exactly as they would be under different
   pinned constants). "Declared accumulator width" throughout §12-§16
   means acc_width of this vector.
2. **No spec-imposed bounds.** Any finite positive widths define a
   valid model. Quality at a given W is a property to measure, never a
   conformance condition (the §1 posture). An ENGINE declares the width
   range it supports in its conformance declaration (fc_conformance);
   refusing a checkpoint whose W is outside its declared range is
   conformant; executing it at any other width is not.
3. **The referee relation.** For checkpoints identical except in W, a
   wider-W evaluation is a valid REFEREE for a narrower one (its exact
   output is a certified basis for the narrow model's delta); the spec
   RECOMMENDS recording the referee W alongside any narrow-W quality
   claim. (This blesses the P-sweep methodology without legislating it.)

## Versioning

Read-compatibility: no stored-format change (the fields exist in every
v4.5-era container); this is a promotion of existing declarations to
normative + a conformance rule for engines. Encoder-side/declaration
semantics -> MINOR bump, v4.5 -> v4.6, per §versioning. Every
v4.5-valid container is v4.6-valid unchanged.

## Open question routed to snug BEFORE their sweep is quotable

The retarget entry says today's width is "P=62 (~95-bit operands)";
every banked container declares acc_width=48. These are different
quantities — presumably P is the wide-path kernels' fixed-point
REPRESENTATION width (an engine-internal choice bounded by
PREC+GUARD<=95), while acc_width is the profile's procedural width (the
model-defining one). The P-sweep MUST state which declared field(s) it
varies and how P maps onto the vector (e.g., sweep acc_width with
seed/exp2 widths fixed? scaled?). A sweep over an engine-internal knob
would measure the engine, not define narrow models.

## Keeper checklist for the landing commit (prepared, awaiting the word)

tex insertions (§12, 3 paragraphs + s/declared accumulator width/the
checkpoint's declared acc_width/ where referenced) -> version/date bump
-> SOURCE_DATE_EPOCH bump in spec/build.sh -> rebuild PDF (tectonic
present locally) -> sha256 pins in reference/v3/fspec3/__init__.py ->
spec/registry.md row -> CLAUDE.md spec pointer -> conformance lint
green -> one commit.
